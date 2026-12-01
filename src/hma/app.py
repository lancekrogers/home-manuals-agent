"""Wiring: build the index, models and graphs from settings. Used by the CLI,
Studio (langgraph.json) and the eval target."""

from __future__ import annotations

from functools import cache

from hma.config import Settings, embeddings, load_settings, structured
from hma.index import ManualIndex
from hma.registry import Registry, load_registry


@cache
def settings() -> Settings:
    return load_settings()


@cache
def index() -> ManualIndex:
    s = settings()
    return ManualIndex(s.data_dir / "index", embeddings(s))


def registry() -> Registry:
    """Loaded fresh each call so devices added by add-source show up."""
    return load_registry(check_files=False)


def device_names() -> dict[str, str]:
    return {d.id: d.name for d in registry()}


def qa_graph(checkpointer=None):
    from hma.config import _chat
    from hma.qa.graph import build_graph
    from hma.qa.nodes import AnswerOut, GradeOut, resolver_schema

    s = settings()
    reg = registry()
    return build_graph(
        index(),
        structured(s.chat_model, AnswerOut, include_raw=True),
        reg,
        grader_llm=structured(s.judge_model, GradeOut),
        rewrite_llm=_chat(s.chat_model),
        resolver_llm=structured(s.chat_model, resolver_schema([d.id for d in reg])),
        vision_llm=structured(s.vision_model, AnswerOut, include_raw=True),
        checkpointer=checkpointer,
    )


def ingest_graph():
    from hma.extract.diagrams import DiagramDescriber
    from hma.ingest.graph import build_ingest_graph
    from hma.registry import DEFAULT_PATH

    s = settings()
    return build_ingest_graph(
        index(),
        registry_path=DEFAULT_PATH,
        image_dir=s.data_dir / "pages",
        transcribe=transcriber(),
        describe=DiagramDescriber(s.vision_model),
    )


def transcriber():
    from hma.extract.vision import VisionTranscriber

    return VisionTranscriber(settings().vision_model)
