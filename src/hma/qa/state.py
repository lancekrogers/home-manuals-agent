"""QAState: the question graph's shared state. Comments name the node that sets each key."""

from __future__ import annotations

from typing import Literal, TypedDict

from langchain_core.documents import Document

Outcome = Literal["answered", "clarify", "not_in_home", "refused"]


class Citation(TypedDict):
    source_id: str
    origin: str
    page_number: int


class Turn(TypedDict):
    """One finished question on a thread, kept for follow-ups."""

    question: str
    device_id: str | None
    outcome: Outcome
    answer: str  # cut to nodes.MAX_ANSWER_CHARS


class QAState(TypedDict, total=False):
    question: str  # input
    # input, or resolve_device / clarify. On a thread that already has turns,
    # send it with every question (None when the user named no device).
    device_id: str | None
    history: list[Turn]  # the terminal nodes append; input for eval rows
    candidates: list[str]  # resolve_device
    documents: list[Document]  # retrieve
    query: str  # rewrite; starts as the question
    retries: int  # rewrite increments (max 2 by default)
    queries_tried: list[str]  # rewrite
    grade: dict  # grade: {answers_question, reason}
    answer: str
    citations: list[Citation]
    diagram_image_path: str | None  # diagram
    outcome: Outcome
