"""QAState: the question graph's shared state (contracts.md "QAState")."""

from __future__ import annotations

from typing import Literal, TypedDict

from langchain_core.documents import Document

Outcome = Literal["answered", "clarify", "not_in_home", "refused"]


class Citation(TypedDict):
    source_id: str
    origin: str
    page_number: int


class QAState(TypedDict, total=False):
    question: str  # input
    device_id: str | None  # input (thin slice) or resolve/clarify (004)
    candidates: list[str]  # resolve (004)
    documents: list[Document]  # retrieve
    query: str  # rewrite (004); starts as the question
    retries: int  # rewrite increments (max 2, 004)
    queries_tried: list[str]  # rewrite
    grade: dict  # grade: {answers_question, reason}
    answer: str
    citations: list[Citation]
    diagram_image_path: str | None  # diagram (006)
    outcome: Outcome
