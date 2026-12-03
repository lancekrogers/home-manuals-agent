"""Question-graph nodes. Each make_* returns one node function.

Dependencies (index, models, registry) come in as arguments, so tests pass
fakes and the graph module stays free of global state.
"""

from __future__ import annotations

import re
from typing import Literal

from langgraph.types import interrupt
from pydantic import BaseModel, Field, create_model

from hma.qa.state import Citation, QAState

ANSWER_SYSTEM = """You answer questions about one smart-home device: {device}.
Use only the manual excerpts below. Each excerpt starts with its number and
where it comes from, like [2] (H60A1.pdf#p6).
- Answer briefly and practically, in the order the manual gives the steps.
- In cited_excerpts, list the numbers of every excerpt you used.
- If the excerpts do not contain the answer, say the manual does not cover it
  and leave cited_excerpts empty. Do not use outside knowledge.

Manual excerpts:
{context}"""


class AnswerOut(BaseModel):
    answer: str = Field(description="The answer for the user")
    cited_excerpts: list[int] = Field(
        description="Numbers of the excerpts used, e.g. [1, 3]"
    )


def excerpt_numbers(documents) -> dict[tuple[str, int], int]:
    """Number each distinct (source, page) in retrieval order, starting at 1.

    A device can have several sources whose pages share numbers (a web page and
    a photo are both "page 1"), so citations are keyed by source and page.
    """
    numbers: dict[tuple[str, int], int] = {}
    for d in documents:
        key = (d.metadata["source_id"], d.metadata["page_number"])
        numbers.setdefault(key, len(numbers) + 1)
    return numbers


def format_context(documents) -> str:
    numbers = excerpt_numbers(documents)
    return "\n\n".join(
        f"[{numbers[(d.metadata['source_id'], d.metadata['page_number'])]}] "
        f"({d.metadata['origin']}) {d.page_content}"
        for d in documents
    )


def citations_for(cited: list[int], documents) -> list[Citation]:
    """Map cited excerpt numbers back to sources; numbers not shown are dropped."""
    numbers = excerpt_numbers(documents)
    out = []
    for d in documents:
        key = (d.metadata["source_id"], d.metadata["page_number"])
        if numbers[key] in cited and key not in {
            (c["source_id"], c["page_number"]) for c in out
        }:
            out.append(
                Citation(
                    source_id=d.metadata["source_id"],
                    origin=d.metadata["origin"],
                    page_number=d.metadata["page_number"],
                )
            )
    return out


def coerce_answer(out) -> AnswerOut | None:
    """Normalize a structured-answer call's result.

    Accepts an AnswerOut, or include_raw output. When the model replied in
    plain text instead of calling the tool (Qwen did, deterministically, for
    "How long does the original Sonos Roam battery last?"), the text becomes
    the answer and its [n] markers become the cited excerpts.
    """
    if out is None or isinstance(out, AnswerOut):
        return out
    if out.get("parsed") is not None:
        return out["parsed"]
    raw = out.get("raw")
    text = getattr(raw, "content", "") if raw is not None else ""
    if not isinstance(text, str) or not text.strip():
        return None
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    answer = re.sub(r"\s*\[\d+\]", "", text).strip()
    return AnswerOut(answer=answer, cited_excerpts=list(dict.fromkeys(cited)))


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
        out = coerce_answer(
            answer_llm.invoke([("system", system), ("human", state["question"])])
        )
        if out is None:  # no tool call and no text: refuse rather than crash or invent
            return {
                "answer": "I couldn't produce an answer from the manual for that.",
                "citations": [],
                "outcome": "refused",
            }
        return {
            "answer": out.answer,
            "citations": citations_for(out.cited_excerpts, docs),
            "outcome": "answered",
        }

    return answer


# --- device resolution --------------------------------------------------------


def resolver_schema(device_ids: list[str]):
    """Structured output whose ids are limited to the registry (or empty)."""
    DeviceId = Literal[tuple(device_ids)]
    return create_model(
        "ResolveOut",
        device_ids=(
            list[DeviceId],
            Field(description="Registry ids the question is about; [] if none"),
        ),
    )


RESOLVE_PROMPT = """Which of these registered smart-home devices is the question about?
Return every device id that could be meant, or [] if none of them fits.
A device whose room is not recorded could be in any room.
Devices:
{devices}"""


def make_resolve_device(registry, resolver_llm=None):
    """Registry match first (names, then a named room); the LLM (bound to
    resolver_schema) only when nothing matched, e.g. "the thing on the kitchen
    ceiling". It is told each device's room."""

    def resolve_device(state: QAState) -> dict:
        given = state.get("device_id")
        if given:
            # an id the registry doesn't know (Studio, API callers) is not in this home
            return {} if given in registry else {"device_id": None, "candidates": []}
        matches = [d.id for d in registry.match(state["question"])]
        if not matches and resolver_llm is not None:
            listing = "\n".join(
                f"- {d.id}: {d.name} ({d.type}), room: {d.room or 'not recorded'}"
                for d in registry
            )
            out = resolver_llm.invoke(
                [
                    ("system", RESOLVE_PROMPT.format(devices=listing)),
                    ("human", state["question"]),
                ]
            )
            # a skipped tool call (seen with Gemma) means no device, not a crash
            matches = list(dict.fromkeys(out.device_ids)) if out is not None else []
        if len(matches) == 1:
            return {"device_id": matches[0], "candidates": []}
        return {"device_id": None, "candidates": matches}

    return resolve_device


def route_after_resolve(state: QAState) -> str:
    if state.get("device_id"):
        return "retrieve"
    return "clarify" if state.get("candidates") else "not_in_home"


def make_clarify(device_names: dict[str, str]):
    def clarify(state: QAState) -> dict:
        candidates = state["candidates"]
        prompt = "Which device do you mean?"
        while True:
            choice = interrupt(
                {
                    "question": prompt,
                    "candidates": candidates,
                    "names": {c: device_names.get(c, c) for c in candidates},
                }
            )
            if choice in candidates:
                return {"device_id": choice, "candidates": []}
            prompt = f"{choice!r} is not one of the options. Which device do you mean?"

    return clarify


def make_not_in_home(registry):
    def not_in_home(state: QAState) -> dict:
        kinds = ", ".join(registry.types())
        return {
            "answer": (
                f"I couldn't find a registered device for that question "
                f'("{state["question"]}"). This home has manuals for: {kinds}.'
            ),
            "citations": [],
            "outcome": "not_in_home",
        }

    return not_in_home


# --- grading, retry and refusal -----------------------------------------------


class GradeOut(BaseModel):
    answers_question: bool = Field(
        description="True only if the excerpts contain the information needed to answer"
    )
    reason: str = Field(description="What is missing, or why the excerpts answer it")
    needs_diagram: bool = Field(
        default=False,
        description="True if the answer depends on a picture: where parts are, layout, wiring",
    )


GRADE_PROMPT = """You check whether manual excerpts can answer a question about {device}.
Answer true only if the excerpts state what is needed. Topic overlap is not enough.
Set needs_diagram when the question is about where something is, how parts are laid
out or connected, or what a labelled part is called.

Question: {question}

Excerpts:
{context}"""


def make_grade(grader_llm, device_names: dict[str, str]):
    def grade(state: QAState) -> dict:
        docs = state.get("documents") or []
        if not docs:
            return {
                "grade": {
                    "answers_question": False,
                    "reason": "no manual text for this device",
                }
            }
        out: GradeOut | None = grader_llm.invoke(
            GRADE_PROMPT.format(
                device=device_names.get(state["device_id"], state["device_id"]),
                question=state["question"],
                context=format_context(docs),
            )
        )
        if out is None:
            # the judge skipped its tool call: count it as a miss, so the run
            # rewrites and tries again instead of crashing or answering ungraded
            return {
                "grade": {
                    "answers_question": False,
                    "reason": "the grader returned no verdict",
                }
            }
        return {"grade": out.model_dump()}

    return grade


def diagram_doc(documents):
    """The highest-ranked retrieved chunk from a page with a diagram, if any."""
    return next((d for d in documents or [] if d.metadata.get("has_diagram")), None)


def make_route_after_grade(max_retries: int):
    """Answer (from text or the diagram), rewrite and search again, or give up."""

    def route_after_grade(state: QAState) -> str:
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

    return route_after_grade


REWRITE_PROMPT = """Rewrite this question as a short search query for a product manual.
The last search missed because: {reason}
Use the words a manual would use (e.g. "status light", "pairing mode", "reset").
Reply with the query only.

Question: {question}
Previous query: {query}"""


def make_rewrite(chat_llm):
    def rewrite(state: QAState) -> dict:
        reply = chat_llm.invoke(
            REWRITE_PROMPT.format(
                reason=state["grade"]["reason"],
                question=state["question"],
                query=state.get("query") or state["question"],
            )
        )
        previous = state.get("query") or state["question"]
        tried = [*state.get("queries_tried", []), previous]
        return {
            "query": reply.content.strip()
            or previous,  # an empty rewrite changes nothing
            "retries": state.get("retries", 0) + 1,
            "queries_tried": tried,
        }

    return rewrite


def make_refuse(device_names: dict[str, str], registry=None):
    def refuse(state: QAState) -> dict:
        device_id = state["device_id"]
        device = device_names.get(device_id, device_id)
        searched = [
            *state.get("queries_tried", []),
            state.get("query") or state["question"],
        ]
        registered = registry is not None and bool(registry.get(device_id).sources)
        if not state.get("documents") and registered:
            # retrieval is filtered to the device, so nothing back means nothing indexed
            text = (
                f"The {device} has a manual registered, but it isn't indexed yet. "
                f"Run: just add-source {device_id}"
            )
        elif not state.get("documents"):
            text = f"I don't have a manual for the {device}, so I can't answer that from its documentation."
        else:
            text = (
                f"The {device} manual I have doesn't cover that. "
                f"I searched for: {'; '.join(dict.fromkeys(searched))}."
            )
        return {"answer": text, "citations": [], "outcome": "refused"}

    return refuse


# --- diagram answers ----------------------------------------------------------

DIAGRAM_SYSTEM = """You answer a question about {device} using a manual page image and excerpts.
Look at the diagram in the image and answer the user's question directly in one to
three sentences: where the part is and what it is next to. Don't describe the page
layout itself. Use only what the image and excerpts show; if they don't show it, say so.
In cited_excerpts, list the numbers of the excerpts you used.

Excerpts:
{context}"""


def make_diagram(vision_llm, device_names: dict[str, str], fallback_llm=None):
    """vision_llm: an image-capable chat model bound to AnswerOut.

    With an image attached, local vision models sometimes skip the structured
    tool call and return None (seen in full-qwen3.8-8ea9fb6a). Then the text
    model answers from the excerpts, which include the indexed diagram
    description, and the page image is still returned.
    """

    def diagram(state: QAState) -> dict:
        import base64
        from pathlib import Path

        from langchain_core.messages import HumanMessage

        docs = state["documents"]
        page = diagram_doc(docs)
        image = page.metadata["image_path"]
        system = DIAGRAM_SYSTEM.format(
            device=device_names.get(state["device_id"], state["device_id"]),
            context=format_context(docs),
        )
        b64 = base64.b64encode(Path(image).read_bytes()).decode()
        message = HumanMessage(
            content=[
                {"type": "text", "text": state["question"]},
                {"type": "image", "base64": b64, "mime_type": "image/png"},
            ]
        )
        out = coerce_answer(vision_llm.invoke([("system", system), message]))
        if out is None and fallback_llm is not None:
            out = coerce_answer(
                fallback_llm.invoke([("system", system), ("human", state["question"])])
            )
        if out is None:
            out = AnswerOut(
                answer="I couldn't read the diagram for that question.",
                cited_excerpts=[],
            )
        citations = citations_for(out.cited_excerpts, docs)
        diagram_cite = Citation(
            source_id=page.metadata["source_id"],
            origin=page.metadata["origin"],
            page_number=page.metadata["page_number"],
        )
        if diagram_cite not in citations:
            citations.append(diagram_cite)  # the picture itself was a source
        return {
            "answer": out.answer,
            "citations": citations,
            "diagram_image_path": image,
            "outcome": "answered",
        }

    return diagram
