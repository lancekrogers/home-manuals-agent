"""Question graph (004).

START -> resolve_device -> one match  -> retrieve -> grade -> answer -> END
                        -> several    -> clarify (interrupt) -> retrieve
                        -> none       -> not_in_home -> END
                               grade fails -> rewrite -> retrieve (max 2)
                                           -> refuse -> END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from hma.qa.nodes import (
    diagram_doc,
    make_answer,
    make_clarify,
    make_diagram,
    make_grade,
    make_not_in_home,
    make_refuse,
    make_resolve_device,
    make_retrieve,
    make_rewrite,
    route_after_resolve,
)
from hma.qa.state import QAState


def build_graph(
    index,
    answer_llm,
    registry,
    *,
    grader_llm,
    rewrite_llm,
    resolver_llm=None,
    vision_llm=None,
    checkpointer=None,
    max_retries: int = 2,
):
    names = {d.id: d.name for d in registry}
    builder = StateGraph(QAState)
    builder.add_node("resolve_device", make_resolve_device(registry, resolver_llm))
    builder.add_node("clarify", make_clarify(names))
    builder.add_node("not_in_home", make_not_in_home(registry))
    builder.add_node("retrieve", make_retrieve(index))
    builder.add_node("grade", make_grade(grader_llm, names))
    builder.add_node("rewrite", make_rewrite(rewrite_llm))
    builder.add_node("answer", make_answer(answer_llm, names))
    builder.add_node(
        "diagram",
        make_diagram(vision_llm or answer_llm, names, fallback_llm=answer_llm),
    )
    builder.add_node("refuse", make_refuse(names))

    builder.add_edge(START, "resolve_device")
    builder.add_conditional_edges(
        "resolve_device", route_after_resolve, ["retrieve", "clarify", "not_in_home"]
    )
    builder.add_edge("clarify", "retrieve")
    builder.add_edge("retrieve", "grade")

    def route_after_grade(state):
        if state["grade"]["answers_question"]:
            wants_picture = state["grade"].get("needs_diagram")
            return (
                "diagram"
                if wants_picture and diagram_doc(state["documents"])
                else "answer"
            )
        if not state.get("documents") or state.get("retries", 0) >= max_retries:
            return "refuse"
        return "rewrite"

    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        ["answer", "diagram", "rewrite", "refuse"],
    )
    builder.add_edge("rewrite", "retrieve")
    for terminal in ("answer", "diagram", "refuse", "not_in_home"):
        builder.add_edge(terminal, END)
    return builder.compile(checkpointer=checkpointer)


def make_graph():
    """Factory for langgraph.json / Studio (the server supplies the checkpointer)."""
    from hma.app import qa_graph

    return qa_graph()
