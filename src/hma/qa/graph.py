"""Question graph.

START -> resolve_device -> one match  -> retrieve -> grade -> answer -> END
                        -> several    -> clarify (interrupt) -> retrieve
                        -> none       -> not_in_home -> END
                               grade fails -> rewrite -> retrieve (max 2)
                                           -> refuse -> END

A thread can hold several questions. resolve_device starts each one clean, and
the nodes that end a turn (answer, diagram, refuse, not_in_home) append it to
`history`, which the next question's resolve, grade, rewrite and answer read.
No node was added for this, so every path above is the same with or without
earlier turns.

Nodes that call a model retry when the model server fails (MODEL_RETRY). A
call that hangs is ended by the client timeout (config.model_timeout), which
then counts as one failed attempt.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from hma.config import transient_model_error
from hma.qa.nodes import (
    make_answer,
    make_clarify,
    make_diagram,
    make_grade,
    make_not_in_home,
    make_refuse,
    make_resolve_device,
    make_retrieve,
    make_rewrite,
    make_route_after_grade,
    remembers,
    route_after_resolve,
)
from hma.qa.state import QAState

MODEL_RETRY = RetryPolicy(max_attempts=3, retry_on=transient_model_error)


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
    retry_policy: RetryPolicy = MODEL_RETRY,
):
    """`max_retries` caps query rewrites; `retry_policy` covers failed model calls."""
    names = {d.id: d.name for d in registry}
    builder = StateGraph(QAState)
    calls_model = {"retry_policy": retry_policy}
    builder.add_node(
        "resolve_device", make_resolve_device(registry, resolver_llm), **calls_model
    )
    builder.add_node("clarify", make_clarify(names))
    builder.add_node("not_in_home", remembers(make_not_in_home(registry)))
    builder.add_node(
        "retrieve", make_retrieve(index), **calls_model
    )  # embeds the query
    builder.add_node("grade", make_grade(grader_llm, names), **calls_model)
    builder.add_node("rewrite", make_rewrite(rewrite_llm), **calls_model)
    builder.add_node("answer", remembers(make_answer(answer_llm, names)), **calls_model)
    builder.add_node(
        "diagram",
        remembers(
            make_diagram(vision_llm or answer_llm, names, fallback_llm=answer_llm)
        ),
        **calls_model,
    )
    builder.add_node("refuse", remembers(make_refuse(names, registry)))

    builder.add_edge(START, "resolve_device")
    builder.add_conditional_edges(
        "resolve_device", route_after_resolve, ["retrieve", "clarify", "not_in_home"]
    )
    builder.add_edge("clarify", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        make_route_after_grade(max_retries),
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
