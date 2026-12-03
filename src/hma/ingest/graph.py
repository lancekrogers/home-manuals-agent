"""add_source graph: validate -> acquire -> extract -> diagrams -> index.

START -> validate --error--> END
         validate -> acquire --error--> END
                             --pdf----> extract_pdf ---\\
                             --web----> extract_web ----> diagrams -> index -> END
                             --photo--> extract_photo -/

`acquire` gets the source into the project. A URL is fetched once: a PDF is
saved under manuals/<device>/ and goes on as a PDF source that remembers its
URL; anything else goes on as a web page. A local file or photo folder from
outside manuals/<device>/ is copied in, so the registry only ever holds
project-relative paths and the original can move or disappear.

Source types: "pdf", "web", "photo", and "url" for a URL whose kind should be
decided by what it serves. "pdf" and "web" with a URL are expectations: a
mismatch is an error, not a silent switch.

Nodes that call a model (transcription, diagram description, embedding) retry
when the model server fails. Transcriptions and descriptions are cached per
page, so a retry resumes where the failed attempt stopped.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import TypedDict
from urllib.parse import unquote, urlparse

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from hma.config import transient_model_error
from hma.extract.diagrams import describe_diagrams
from hma.extract.pdf import extract_pdf
from hma.extract.photo import extract_photos, photo_paths
from hma.extract.web import extract_web, fetch
from hma.records import PageRecord, sha256_hex
from hma.registry import RegistryError, Source, load_registry

MODEL_RETRY = RetryPolicy(max_attempts=3, retry_on=transient_model_error)
SOURCE_TYPES = ("pdf", "web", "photo", "url")


class IngestState(TypedDict, total=False):
    device_id: str
    source_type: str  # pdf | web | photo | url (decide by what the URL serves)
    location: str  # PDF path, URL, or photo directory / comma-separated files
    pages: str | None
    vision: bool
    url: str | None  # acquire: where a PDF was downloaded from
    sha256: str | None  # acquire: of the PDF or photo bytes
    html: str | None  # acquire: the fetched page, for extract_web
    records: list[dict]  # PageRecord as dicts, so Studio can serialize state
    diagram_misses: list[int]  # diagrams: pages the vision model gave no verdict on
    error: str | None
    result: dict


def is_url(location: str) -> bool:
    return location.startswith(("http://", "https://"))


def make_validate(registry_path: Path):
    def validate(state: IngestState) -> dict:
        try:
            load_registry(registry_path, check_files=False).get(state["device_id"])
        except RegistryError as err:
            return {"error": str(err)}
        kind = state.get("source_type", "pdf")
        if kind not in SOURCE_TYPES:
            return {
                "error": f"unsupported source type {kind!r} (pdf, web, photo or url)"
            }
        location = state.get("location") or ""
        if kind == "pdf" and not is_url(location) and not Path(location).is_file():
            return {"error": f"file not found: {location}"}
        if kind in ("web", "url") and not is_url(location):
            return {"error": f"not a web URL: {location}"}
        return {"error": None}

    return validate


def pdf_name(url: str) -> str:
    """A file name for a downloaded PDF, from the last part of its URL."""
    name = Path(unquote(urlparse(url).path)).name or "manual"
    return name if name.lower().endswith(".pdf") else f"{name}.pdf"


def _store(data: bytes, target: Path) -> None:
    """Write `data` to `target`, refusing to replace a different file."""
    if target.is_file():
        if target.read_bytes() == data:
            return
        raise ValueError(
            f"{target} already exists with different content; rename one of them"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data)  # a failed write never leaves a half file in place
    partial.replace(target)


def _inside(path: Path, folder: Path) -> bool:
    return path.resolve().is_relative_to(folder.resolve())


def make_acquire(manuals_dir: Path, fetcher=fetch):
    def from_url(state: IngestState, home: Path) -> dict:
        kind, url = state.get("source_type"), state["location"]
        body = fetcher(url)
        served_pdf = isinstance(body, bytes) and body.startswith(b"%PDF")
        if kind == "pdf" and not served_pdf:
            return {"error": f"expected a PDF at {url}, but it serves a web page"}
        if kind == "web" and served_pdf:
            return {"error": f"{url} serves a PDF, not a web page; add it as a PDF"}
        if not served_pdf:
            html = body.decode(errors="replace") if isinstance(body, bytes) else body
            return {"source_type": "web", "html": html}
        target = home / pdf_name(url)
        _store(body, target)
        return {
            "source_type": "pdf",
            "location": target.as_posix(),
            "url": url,
            "sha256": sha256_hex(body),
        }

    def from_pdf(state: IngestState, home: Path) -> dict:
        path = Path(state["location"])
        data = path.read_bytes()
        if not _inside(path, home):
            if not data.startswith(b"%PDF"):
                raise ValueError(f"not a PDF: {path}")
            _store(data, home / path.name)
            path = home / path.name
        return {"location": path.as_posix(), "sha256": sha256_hex(data)}

    def from_photos(state: IngestState, home: Path) -> dict:
        location = state["location"]
        paths = photo_paths(location)
        digest = sha256_hex(b"".join(p.read_bytes() for p in paths))
        if all(_inside(p, home) for p in paths):
            return {"sha256": digest}
        folder = Path(location)
        target = home / (folder.name if folder.is_dir() else "photos")
        for p in paths:
            _store(p.read_bytes(), target / p.name)
        if folder.is_dir():
            return {"location": target.as_posix(), "sha256": digest}
        copied = ",".join((target / p.name).as_posix() for p in paths)
        return {"location": copied, "sha256": digest}

    def acquire(state: IngestState) -> dict:
        home = Path(manuals_dir) / state["device_id"]
        kind = state.get("source_type", "pdf")
        try:
            if is_url(state["location"]):
                return from_url(state, home)
            return (
                from_photos(state, home) if kind == "photo" else from_pdf(state, home)
            )
        except (ValueError, OSError) as err:
            return {"error": str(err)}

    return acquire


def route(state: IngestState) -> str:
    return END if state.get("error") else "acquire"


def route_after_acquire(state: IngestState) -> str:
    if state.get("error"):
        return END
    return f"extract_{state.get('source_type', 'pdf')}"


def _extract_node(extract):
    """Wrap an extractor: records go into state as dicts, failures into `error`."""

    def node(state: IngestState) -> dict:
        try:
            records = extract(state)
        except (ValueError, FileNotFoundError) as err:
            return {"error": str(err)}
        if not any(r.text.strip() for r in records):
            return {"error": f"no text found in {state['location']}"}
        return {"records": [asdict(r) for r in records]}

    return node


def make_extract_pdf(image_dir: Path, transcribe):
    return _extract_node(
        lambda s: extract_pdf(
            s["location"],
            s["device_id"],
            pages=s.get("pages"),
            vision=s.get("vision", False),
            image_dir=image_dir,
            transcribe=transcribe,
        )
    )


def make_extract_web(snapshot_dir: Path):
    """The page was fetched by `acquire`; this reads it from state."""
    return _extract_node(
        lambda s: extract_web(
            s["location"],
            s["device_id"],
            snapshot_dir=snapshot_dir,
            fetcher=lambda url: s["html"],
        )
    )


def make_extract_photo(image_dir: Path, transcribe):
    return _extract_node(
        lambda s: extract_photos(
            s["location"], s["device_id"], image_dir=image_dir, transcribe=transcribe
        )
    )


def route_after_extract(state: IngestState) -> str:
    return END if state.get("error") else "diagrams"


def make_diagrams(describe):
    """Flag and describe diagrams on page images. Web records pass through."""

    def diagrams(state: IngestState) -> dict:
        if describe is None:
            return {}
        records = [PageRecord(**r) for r in state["records"]]
        missed: list[int] = []
        described = describe_diagrams(records, describe, no_verdict=missed)
        return {"records": [asdict(r) for r in described], "diagram_misses": missed}

    return diagrams


def make_index(index, registry_path: Path):
    def index_node(state: IngestState) -> dict:
        records = [PageRecord(**r) for r in state["records"]]
        source_id = records[0].source_id
        replaced = index.delete_source(source_id)
        chunks = index.add_records(records)
        kind = state.get("source_type", "pdf")
        # a web page has no file to hash: hash what was extracted from it instead
        text_hash = sha256_hex("\n".join(r.text for r in records))
        registry = load_registry(registry_path, check_files=False)
        source = Source(
            type=kind,
            location=state["location"],
            added=date.today().isoformat(),
            pages=state.get("pages"),
            vision=state.get("vision", False),
            url=state.get("url"),
            sha256=text_hash if kind == "web" else state.get("sha256"),
        )
        new = registry.add_source(state["device_id"], source)
        registry.save()
        result = {
            "source_id": source_id,
            "location": source.location,
            "pages": len(records),
            "transcribed": sum(r.transcribed for r in records),
            "diagrams": sum(r.has_diagram for r in records),
            "diagram_misses": state.get("diagram_misses", []),
            "chunks": chunks,
            "replaced": replaced,
            "new_source": new,
            "sha256": source.sha256,
        }
        return {"result": result, "records": [], "html": None}

    return index_node


def build_ingest_graph(
    index,
    *,
    registry_path: Path,
    image_dir: Path,
    transcribe,
    manuals_dir: Path = Path("manuals"),
    snapshot_dir: Path | None = None,
    fetcher=None,
    describe=None,
):
    snapshot_dir = snapshot_dir or Path(image_dir).parent / "snapshots"
    calls_model = {"retry_policy": MODEL_RETRY}
    builder = StateGraph(IngestState)
    builder.add_node("validate", make_validate(registry_path))
    builder.add_node("acquire", make_acquire(manuals_dir, fetcher or fetch))
    builder.add_node(
        "extract_pdf", make_extract_pdf(image_dir, transcribe), **calls_model
    )
    builder.add_node("extract_web", make_extract_web(snapshot_dir))
    builder.add_node(
        "extract_photo", make_extract_photo(image_dir, transcribe), **calls_model
    )
    builder.add_node("diagrams", make_diagrams(describe), **calls_model)
    builder.add_node("index", make_index(index, registry_path), **calls_model)
    builder.add_edge(START, "validate")
    extractors = ["extract_pdf", "extract_web", "extract_photo"]
    builder.add_conditional_edges("validate", route, ["acquire", END])
    builder.add_conditional_edges("acquire", route_after_acquire, [*extractors, END])
    for node in extractors:
        builder.add_conditional_edges(node, route_after_extract, ["diagrams", END])
    builder.add_edge("diagrams", "index")
    builder.add_edge("index", END)
    return builder.compile()


def make_graph():
    """Factory for langgraph.json / Studio."""
    from hma.app import ingest_graph

    return ingest_graph()
