"""Question-graph nodes. Each make_* returns one node function.

Dependencies (index, models, registry) come in as arguments, so tests pass
fakes and the graph module stays free of global state.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from hma.qa.state import Citation, QAState

ANSWER_SYSTEM = """You answer questions about one smart-home device: {device}.
Use only the manual excerpts below. Each excerpt starts with its page label, like [p6].
- Answer briefly and practically, in the order the manual gives the steps.
- In cited_pages, list the page numbers of every excerpt you used.
- If the excerpts do not contain the answer, say the manual does not cover it
  and leave cited_pages empty. Do not use outside knowledge.

Manual excerpts:
{context}"""


class AnswerOut(BaseModel):
    answer: str = Field(description="The answer for the user")
    cited_pages: list[int] = Field(description="Page numbers of the excerpts used")


def format_context(documents) -> str:
    return "\n\n".join(
        f"[p{d.metadata['page_number']}] {d.page_content}" for d in documents
    )


def citations_for(pages: list[int], documents) -> list[Citation]:
    """Keep only cited pages that were actually retrieved, in retrieval order."""
    seen, out = set(), []
    for d in documents:
        page = d.metadata["page_number"]
        if page in pages and page not in seen:
            seen.add(page)
            out.append(
                Citation(
                    source_id=d.metadata["source_id"],
                    origin=d.metadata["origin"],
                    page_number=page,
                )
            )
    return out


def make_retrieve(index, k: int = 4):
    def retrieve(state: QAState) -> dict:
        query = state.get("query") or state["question"]
        return {"documents": index.search(state["device_id"], query, k=k)}

    return retrieve


def make_answer(answer_llm, device_names: dict[str, str]):
    """answer_llm: a chat model already bound to AnswerOut (config.structured)."""

    def answer(state: QAState) -> dict:
        docs = state["documents"]
        system = ANSWER_SYSTEM.format(
            device=device_names.get(state["device_id"], state["device_id"]),
            context=format_context(docs),
        )
        out: AnswerOut = answer_llm.invoke(
            [("system", system), ("human", state["question"])]
        )
        return {
            "answer": out.answer,
            "citations": citations_for(out.cited_pages, docs),
            "outcome": "answered",
        }

    return answer
