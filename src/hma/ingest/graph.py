"""add_source graph: validate -> route by source type -> extract -> index.

START -> validate --error--> END
                 --pdf----> extract_pdf ---\\
                 --web----> extract_web ----> diagrams -> index -> END
                 --photo--> extract_photo -/

Nodes that call a model (transcription, diagram description, embedding) retry
when the model server fails. Transcriptions and descriptions are cached per
page, so a retry resumes where the failed attempt stopped.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from hma.config import transient_model_error
from hma.extract.diagrams import describe_diagrams
from hma.extract.pdf import extract_pdf
from hma.extract.photo import extract_photos
from hma.extract.web import extract_web
from hma.records import PageRecord
from hma.registry import RegistryError, Source, load_registry

MODEL_RETRY = RetryPolicy(max_attempts=3, retry_on=transient_model_error)


class IngestState(TypedDict, total=False):
    device_id: str
    source_type: str  # pdf | web | photo
    location: str  # PDF path, URL, or photo directory / comma-separated files
    pages: str | None
    vision: bool
    records: list[dict]  # PageRecord as dicts, so Studio can serialize state
    error: str | None
    result: dict


def make_validate(registry_path: Path):
    def validate(state: IngestState) -> dict:
        try:
            load_registry(registry_path, check_files=False).get(state["device_id"])
        except RegistryError as err:
            return {"error": str(err)}
        kind = state.get("source_type", "pdf")
        if kind not in ("pdf", "web", "photo"):
            return {"error": f"unsupported source type {kind!r} (pdf, web or photo)"}
        location = state.get("location") or ""
        if kind == "pdf" and not Path(location).is_file():
            return {"error": f"file not found: {location}"}
        if kind == "web" and not location.startswith(("http://", "https://")):
            return {"error": f"not a web URL: {location}"}
        return {"error": None}

    return validate


def route(state: IngestState) -> str:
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
        if not records:
            return {"error": f"nothing extracted from {state['location']}"}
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


def make_extract_web(snapshot_dir: Path, fetcher=None):
    kwargs = {"fetcher": fetcher} if fetcher else {}
    return _extract_node(
        lambda s: extract_web(
            s["location"], s["device_id"], snapshot_dir=snapshot_dir, **kwargs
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
        return {"records": [asdict(r) for r in describe_diagrams(records, describe)]}

    return diagrams


def make_index(index, registry_path: Path):
    def index_node(state: IngestState) -> dict:
        records = [PageRecord(**r) for r in state["records"]]
        source_id = records[0].source_id
        replaced = index.delete_source(source_id)
        chunks = index.add_records(records)
        registry = load_registry(registry_path, check_files=False)
        source = Source(
            type=state.get("source_type", "pdf"),
            location=state["location"],
            added=date.today().isoformat(),
            pages=state.get("pages"),
            vision=state.get("vision", False),
        )
        new = registry.add_source(state["device_id"], source)
        if new:
            registry.save()
        result = {
            "source_id": source_id,
            "pages": len(records),
            "chunks": chunks,
            "replaced": replaced,
            "new_source": new,
        }
        return {"result": result, "records": []}

    return index_node


def build_ingest_graph(
    index,
    *,
    registry_path: Path,
    image_dir: Path,
    transcribe,
    snapshot_dir: Path | None = None,
    fetcher=None,
    describe=None,
):
    snapshot_dir = snapshot_dir or Path(image_dir).parent / "snapshots"
    builder = StateGraph(IngestState)
    calls_model = {"retry_policy": MODEL_RETRY}
    builder.add_node("validate", make_validate(registry_path))
    builder.add_node(
        "extract_pdf", make_extract_pdf(image_dir, transcribe), **calls_model
    )
    builder.add_node("extract_web", make_extract_web(snapshot_dir, fetcher))
    builder.add_node(
        "extract_photo", make_extract_photo(image_dir, transcribe), **calls_model
    )
    builder.add_node("diagrams", make_diagrams(describe), **calls_model)
    builder.add_node("index", make_index(index, registry_path), **calls_model)
    builder.add_edge(START, "validate")
    extractors = ["extract_pdf", "extract_web", "extract_photo"]
    builder.add_conditional_edges("validate", route, [*extractors, END])
    for node in extractors:
        builder.add_conditional_edges(node, route_after_extract, ["diagrams", END])
    builder.add_edge("diagrams", "index")
    builder.add_edge("index", END)
    return builder.compile()


def make_graph():
    """Factory for langgraph.json / Studio."""
    from hma.app import ingest_graph

    return ingest_graph()
