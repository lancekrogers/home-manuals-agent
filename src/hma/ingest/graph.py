"""ingest graph. Placeholder until it is implemented; exported so langgraph.json resolves."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class _PlaceholderState(TypedDict, total=False):
    note: str


def _placeholder(state: _PlaceholderState) -> dict:
    return {"note": "ingest graph not implemented yet"}


_builder = StateGraph(_PlaceholderState)
_builder.add_node("placeholder", _placeholder)
_builder.add_edge(START, "placeholder")
_builder.add_edge("placeholder", END)
graph = _builder.compile()
