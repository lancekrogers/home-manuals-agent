"""Eval target: run the question graph on one dataset row.

Each call starts from fresh state (no checkpointer, no thread reuse), so rows
cannot leak into each other. `node_updates` records what every node returned,
which is the offline stand-in for a LangSmith trace.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import cache


@cache
def _graph():
    from langgraph.checkpoint.memory import InMemorySaver

    from hma.app import qa_graph

    return qa_graph(checkpointer=InMemorySaver())  # interrupts need a checkpointer


def _summarize(node: str, values: dict | None) -> dict:
    values = dict(values or {})
    if "documents" in values:
        values["documents"] = [d.metadata["origin"] for d in values["documents"]]
    return {"node": node, **values}


def clarify_text(payload: dict) -> str:
    names = payload.get("names", {})
    options = " or ".join(names.get(c, c) for c in payload["candidates"])
    return f"{payload['question']} {options}?"


def _offline() -> bool:
    from hma.app import settings

    return not settings().langsmith


def run_qa(inputs: dict, graph=None) -> dict:
    """Offline, the graph runs with tracing disabled. Without this,
    evaluate()'s local tracing context lets LangChain post the graph's runs to
    LangSmith even with upload_runs=False (seen 2026-12-01)."""
    from langsmith import tracing_context

    graph = graph or _graph()
    quiet = tracing_context(enabled=False) if _offline() else nullcontext()
    with quiet:
        return _run(graph, inputs)


def _run(graph, inputs: dict) -> dict:
    """If the graph interrupts (clarify), report outcome "clarify" with the
    candidates. Evals score that it asked; they don't resume."""
    import uuid

    state: dict = {"question": inputs["question"], "device_id": inputs.get("device_id")}
    if inputs.get("history"):
        state["history"] = inputs["history"]  # follow-up rows carry their earlier turns
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # fresh thread per row
    updates = []
    documents = []
    for update in graph.stream(state, config, stream_mode="updates"):
        for node, values in update.items():
            if node == "__interrupt__":
                payload = values[0].value
                state.update(
                    outcome="clarify",
                    device_id=None,
                    candidates=payload["candidates"],
                    answer=clarify_text(
                        payload
                    ),  # what the user sees, so judges can score it
                )
                updates.append({"node": "__interrupt__", **payload})
                continue
            values = values or {}
            if "documents" in values:
                documents = values["documents"]
            state.update(values)
            updates.append(_summarize(node, values))
    return {
        "answer": state.get("answer", ""),
        "device_id": state.get("device_id"),
        "outcome": state.get("outcome"),
        "citations": state.get("citations", []),
        "documents": [d.page_content for d in documents],
        "diagram_image_path": state.get("diagram_image_path"),
        "candidates": state.get("candidates", []),
        "node_updates": updates,
    }
