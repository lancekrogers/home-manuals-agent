"""Question graph. Thin slice: START -> retrieve -> answer -> END."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from hma.qa.nodes import make_answer, make_retrieve
from hma.qa.state import QAState


def build_graph(index, answer_llm, device_names: dict[str, str], checkpointer=None):
    builder = StateGraph(QAState)
    builder.add_node("retrieve", make_retrieve(index))
    builder.add_node("answer", make_answer(answer_llm, device_names))
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "answer")
    builder.add_edge("answer", END)
    return builder.compile(checkpointer=checkpointer)


def make_graph():
    """Factory for langgraph.json / Studio: builds the graph from .env settings."""
    from hma.app import qa_graph

    return qa_graph()
