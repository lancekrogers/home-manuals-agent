"""add_source graph: validate -> route by source type -> extract -> index.

START -> validate --error--> END
                 --pdf----> extract_pdf -> index -> END
                 --web/photo--> unsupported -> END   (wired in 005)
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from hma.extract.pdf import extract_pdf
from hma.records import PageRecord
from hma.registry import RegistryError, Source, load_registry


class IngestState(TypedDict, total=False):
    device_id: str
    source_type: str  # pdf | web | photo
    location: str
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
        if kind == "pdf" and not Path(state["location"]).is_file():
            return {"error": f"file not found: {state['location']}"}
        return {"error": None}

    return validate


def route(state: IngestState) -> str:
    if state.get("error"):
        return END
    return {"pdf": "extract_pdf"}.get(state.get("source_type", "pdf"), "unsupported")


def unsupported(state: IngestState) -> dict:
    return {"error": f"{state['source_type']} sources are not supported yet"}


def make_extract_pdf(image_dir: Path, transcribe):
    def extract(state: IngestState) -> dict:
        try:
            records = extract_pdf(
                state["location"],
                state["device_id"],
                pages=state.get("pages"),
                vision=state.get("vision", False),
                image_dir=image_dir,
                transcribe=transcribe,
            )
        except (ValueError, FileNotFoundError) as err:
            return {"error": str(err)}
        return {"records": [asdict(r) for r in records]}

    return extract


def route_after_extract(state: IngestState) -> str:
    return END if state.get("error") else "index"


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


def build_ingest_graph(index, *, registry_path: Path, image_dir: Path, transcribe):
    builder = StateGraph(IngestState)
    builder.add_node("validate", make_validate(registry_path))
    builder.add_node("unsupported", unsupported)
    builder.add_node("extract_pdf", make_extract_pdf(image_dir, transcribe))
    builder.add_node("index", make_index(index, registry_path))
    builder.add_edge(START, "validate")
    builder.add_conditional_edges(
        "validate", route, ["extract_pdf", "unsupported", END]
    )
    builder.add_conditional_edges("extract_pdf", route_after_extract, ["index", END])
    builder.add_edge("unsupported", END)
    builder.add_edge("index", END)
    return builder.compile()


def make_graph():
    """Factory for langgraph.json / Studio."""
    from hma.app import ingest_graph

    return ingest_graph()
