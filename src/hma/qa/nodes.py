"""Question-graph nodes. Each make_* returns one node function.

Dependencies (index, models, registry) come in as arguments, so tests pass
fakes and the graph module stays free of global state.
"""

from __future__ import annotations

import re
from typing import Literal

from langgraph.types import interrupt
from pydantic import BaseModel, Field, create_model

from hma.qa.state import Citation, QAState, Turn

# --- conversation -------------------------------------------------------------
#
# A thread keeps its finished turns in `history`, so "that didn't work, what
# next?" has something to refer to. It is capped: the manual excerpts, not the
# chat, should fill the prompt.

MAX_TURNS = 4
MAX_ANSWER_CHARS = 600

# What resolve_device clears at the start of every question. On a thread with
# earlier turns these keys still hold the previous question's values: a
# leftover `retries` would refuse at once, a leftover `query` would search for
# the wrong thing.
TURN_RESET = {
    "candidates": [],
    "documents": [],
    "query": None,
    "retries": 0,
    "queries_tried": [],
    "grade": None,
    "answer": "",
    "citations": [],
    "diagram_image_path": None,
    "outcome": None,
}


def conversation(state: QAState) -> str:
    """Earlier turns about the device now in question, as prompt text ("" if none)."""
    turns = [
        t
        for t in state.get("history") or []
        if t["device_id"] and t["device_id"] == state.get("device_id")
    ]
    if not turns:
        return ""
    lines = [f"User: {t['question']}\nAssistant: {t['answer']}" for t in turns]
    return "Earlier in this conversation:\n" + "\n".join(lines)


def remembers(node):
    """Wrap a node that ends a turn so the turn is appended to `history`."""

    def ends_turn(state: QAState) -> dict:
        out = node(state)
        turn = Turn(
            question=state["question"],
            device_id=state.get("device_id"),
            outcome=out["outcome"],
            answer=out["answer"][:MAX_ANSWER_CHARS],
        )
        history = [*(state.get("history") or []), turn][-MAX_TURNS:]
        return {**out, "history": history}

    return ends_turn


FOLLOW_UP = """

{conversation}
The user's next message continues this conversation. Answer it; don't repeat
steps you already gave unless they ask for them again."""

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


def clean_answer(text: str) -> tuple[str, list[int]]:
    """An answer without the pieces of the answer schema the model sometimes
    writes into it, and the excerpt numbers those pieces listed.

    Shapes seen on the local models, each one a test: a "Cited excerpts:"
    line; <answer>, <cited_excerpts> and <excerpts> tags; a second copy of
    the answer as JSON in <answer-out>; the whole reply as a JSON object; a
    tool call whose answer field ends with `", "cited_excerpts": [1]`.
    """
    cited: list[int] = []

    def listed(match: re.Match) -> str:
        cited.extend(int(n) for n in re.findall(r"\d+", match.group("numbers")))
        return ""

    text = re.sub(r"(?is)<answer-out>.*?</answer-out>", "", text)
    text = re.sub(
        r"(?is)<(?P<tag>[a-z_-]*excerpts?)>(?P<numbers>.*?)</(?P=tag)>", listed, text
    )
    text = re.sub(
        r"(?im)^[ \t]*cited[ _]excerpts?:(?P<numbers>[ \t\d\[\],]*)$", listed, text
    )
    text = re.sub(
        r"""(?is)"\s*,\s*"cited_excerpts"\s*:\s*\[?(?P<numbers>[\d,\s]*)\]?\s*\}?\s*$""",
        listed,
        text,
    )
    text = re.sub(r'''(?is)^\s*\{\s*"answer"\s*:\s*"''', "", text)
    tagged = re.search(r"(?is)<answer>(.*?)</answer>", text)
    if tagged and tagged.group(1).strip():
        text = tagged.group(1)
    text = re.sub(r"(?i)</?(?:answer|tool_call|[a-z_-]*excerpts?)>", "", text)
    return text.strip(), cited


def coerce_answer(out) -> AnswerOut | None:
    """Normalize a structured-answer call's result.

    Accepts an AnswerOut, or include_raw output. When the model replied in
    plain text instead of calling the tool (Qwen did, deterministically, for
    "How long does the original Sonos Roam battery last?"), the text becomes
    the answer and its [n] markers become the cited excerpts.
    Either way the answer goes through clean_answer. Returns None when
    nothing is left of it.
    """
    if out is None:
        return None
    if not isinstance(out, AnswerOut) and out.get("parsed") is not None:
        out = out["parsed"]
    if isinstance(out, AnswerOut):
        answer, extra = clean_answer(out.answer)
        if answer == out.answer:
            return out
        cited = list(dict.fromkeys([*out.cited_excerpts, *extra]))
        return AnswerOut(answer=answer, cited_excerpts=cited) if answer else None
    raw = out.get("raw")
    text = getattr(raw, "content", "") if raw is not None else ""
    if not isinstance(text, str) or not text.strip():
        return None
    text, listed = clean_answer(text)
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)] + listed
    answer = re.sub(r"\s*\[\d+\]", "", text).strip()
    if not answer:
        return None
    return AnswerOut(answer=answer, cited_excerpts=list(dict.fromkeys(cited)))


def follow_up(state: QAState) -> str:
    """Text added to an answer prompt when the thread has earlier turns."""
    earlier = conversation(state)
    return FOLLOW_UP.format(conversation=earlier) if earlier else ""


def before_question(state: QAState) -> str:
    """The conversation, placed before "Question:" in the grade and rewrite prompts."""
    earlier = conversation(state)
    return f"{earlier}\n\n" if earlier else ""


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
        ) + follow_up(state)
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

RESOLVE_CONTINUES = """

The conversation so far has been about the {name} ({device_id}). A question
that names no device ("that didn't work", "how do I reset it?") continues that
conversation: return {device_id}. Return [] only when the question is plainly
about some other device that is not listed."""

RESOLVE_SHARED_WORD = """

The conversation so far has been about the {name} ({device_id}). The question
uses a word that also fits {others}. If it is still about the {name} (one of
its lights, buttons or parts, or the step just tried), return {device_id}. If
it has plainly moved on to one of the others, return that one. If you can't
tell, return every device it could mean."""

RESOLVE_NOT_HERE = """

The previous question ("{question}") was about a device that is not registered
in this home. A question that names no device continues that conversation:
return []."""


def make_resolve_device(registry, resolver_llm=None):
    """Registry match first (names, then a named room); the LLM (bound to
    resolver_schema) only when nothing matched, e.g. "the thing on the kitchen
    ceiling". It is told each device's room.

    This is every question's first node, so it also clears what the previous
    question on the thread left behind (TURN_RESET).

    Follow-ups: a question that names no device continues with the previous
    turn's device, and searches with the previous question in front of the new
    one. With a resolver LLM, the LLM decides whether such a question continues
    the conversation or is about something this home doesn't have, and whether
    a word several devices share ("the light") still means the device under
    discussion.
    """

    def ask_llm(
        question: str, carried: str | None, last=None, shared: list[str] | None = None
    ) -> list[str] | None:
        listing = "\n".join(
            f"- {d.id}: {d.name} ({d.type}), room: {d.room or 'not recorded'}"
            for d in registry
        )
        system = RESOLVE_PROMPT.format(devices=listing)
        if carried and shared:
            system += RESOLVE_SHARED_WORD.format(
                name=registry.get(carried).name,
                device_id=carried,
                others=", ".join(shared),
            )
        elif carried:
            system += RESOLVE_CONTINUES.format(
                name=registry.get(carried).name, device_id=carried
            )
        elif last and last["outcome"] == "not_in_home":
            system += RESOLVE_NOT_HERE.format(question=last["question"])
        out = resolver_llm.invoke([("system", system), ("human", question)])
        # a skipped tool call (seen with Gemma) is no verdict, not a crash
        return list(dict.fromkeys(out.device_ids)) if out is not None else None

    def resolve_device(state: QAState) -> dict:
        history = state.get("history") or []
        last = history[-1] if history else None
        carried = last["device_id"] if last else None
        if carried not in registry:
            carried = None
        given = state.get("device_id")
        if given and given != carried:
            # an id the registry doesn't know (Studio, API callers) is not in this home
            unknown = {} if given in registry else {"device_id": None}
            return {**TURN_RESET, **unknown}
        # `given` is now empty, or the previous turn's device: named again, or
        # left in the thread by a caller that sent only the question. Either
        # way a device named in the question wins.
        question = state["question"]
        matches = [d.id for d in registry.match(question)]
        continues = False
        if len(matches) > 1 and carried in matches:
            # "the light" in a conversation about one of the lights is that light
            matches, continues = [carried], True
        elif len(matches) > 1 and carried and not registry.names_one(question):
            # a shared word, in a conversation about some other device: "the
            # third light is still off" may be that device's light or one of
            # the lights. The resolver decides; when it can't, ask, with the
            # device under discussion first.
            offered = [carried, *matches]
            asked = (
                ask_llm(question, carried, shared=matches)
                if resolver_llm is not None
                else None
            )
            decided = asked is not None and len(asked) == 1 and asked[0] in offered
            matches = asked if decided else offered
            continues = matches == [carried]
        elif not matches and given:
            matches, continues = [given], True
        elif not matches and carried:
            asked = ask_llm(question, carried) if resolver_llm is not None else None
            matches = [carried] if asked is None else asked
            continues = matches == [carried]
        elif not matches and resolver_llm is not None:
            matches = ask_llm(question, None, last) or []
        if len(matches) != 1:
            return {**TURN_RESET, "device_id": None, "candidates": matches}
        out = {**TURN_RESET, "device_id": matches[0]}
        if continues:
            # "what next?" finds nothing by itself: search with what it follows
            out["query"] = f"{last['question']} {question}"
        return out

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

{conversation}Question: {question}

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
                conversation=before_question(state),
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

{conversation}Question: {question}
Previous query: {query}"""


def make_rewrite(chat_llm):
    def rewrite(state: QAState) -> dict:
        reply = chat_llm.invoke(
            REWRITE_PROMPT.format(
                reason=state["grade"]["reason"],
                conversation=before_question(state),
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
        ) + follow_up(state)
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
