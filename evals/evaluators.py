"""Evaluators. Code checks first; LLM judges use HMA_JUDGE_MODEL (another family)."""

from __future__ import annotations

import json
import re
from functools import cache

from pydantic import BaseModel, Field

from evals.compare import JUDGE_ERROR


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def must_include(outputs: dict, reference_outputs: dict) -> dict:
    """Troubleshooting exact match: every reference term appears in the answer.

    Rows without `must_include` terms are skipped (score None).
    """
    terms = reference_outputs.get("must_include") or []
    if not terms:
        return {
            "key": "must_include",
            "score": None,
            "comment": "no terms for this row",
        }
    answer = _norm(outputs.get("answer", ""))
    missing = [t for t in terms if _norm(t) not in answer]
    return {
        "key": "must_include",
        "score": int(not missing),
        "comment": f"missing: {missing}" if missing else "all terms present",
    }


def device_resolution(outputs: dict, reference_outputs: dict) -> dict:
    """Right device for answered and refused rows; asked (with the right
    candidates) for ambiguous rows; reported not-in-home when nothing matches."""
    expected = reference_outputs["outcome"]
    got = outputs.get("outcome")
    if expected == "clarify":
        ok = got == "clarify" and set(outputs.get("candidates") or []) == set(
            reference_outputs["candidates"]
        )
    elif expected == "not_in_home":
        ok = got == "not_in_home"
    else:
        ok = outputs.get("device_id") == reference_outputs["device_id"]
    return {
        "key": "device_resolution",
        "score": int(ok),
        "comment": f"expected {expected}/{reference_outputs.get('device_id')}, "
        f"got {got}/{outputs.get('device_id')} {outputs.get('candidates') or ''}",
    }


def refusal(outputs: dict, reference_outputs: dict) -> dict:
    """Refused exactly when the reference expects a refusal. Rows whose expected
    outcome is clarify or not_in_home are scored by device_resolution instead."""
    expected = reference_outputs["outcome"]
    if expected in ("clarify", "not_in_home"):
        return {
            "key": "refusal",
            "score": None,
            "comment": "scored by device_resolution",
        }
    got = outputs.get("outcome")
    if got is None:  # the run crashed or returned nothing: never a pass
        return {"key": "refusal", "score": 0, "comment": "no outcome"}
    refused = got == "refused"
    return {
        "key": "refusal",
        "score": int(refused == (expected == "refused")),
        "comment": f"expected {expected}, got {outputs.get('outcome')}",
    }


STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "your",
    "you",
    "it",
    "is",
    "are",
    "be",
    "this",
    "that",
    "from",
    "then",
    "should",
    "say",
    "does",
    "doesn't",
    "manual",
    "agent",
    "cover",
    "covers",
}


def key_terms(reference_outputs: dict) -> list[str]:
    """must_include terms plus content words from the reference's first sentence."""
    first = re.split(r"(?<=[.!?])\s", reference_outputs.get("answer", ""), maxsplit=1)[
        0
    ]
    words = [
        w
        for w in re.findall(r"[a-z0-9.]+", first.lower())
        if len(w) > 3 and w not in STOPWORDS
    ]
    return list(
        dict.fromkeys(
            [*(t.lower() for t in reference_outputs.get("must_include", [])), *words]
        )
    )


def make_citation_check(page_text):
    """page_text(source_id, page_number) -> (text, device_id); index.page_text in practice.

    A citation is valid when its page belongs to the expected device and holds
    every must_include term and at least half of the reference's key words.
    Score = fraction of valid citations; answered rows with none score 0.
    """

    def citation_check(outputs: dict, reference_outputs: dict) -> dict:
        if (
            reference_outputs.get("outcome") != "answered"
            or outputs.get("outcome") != "answered"
        ):
            return {"key": "citations", "score": None, "comment": "not an answered row"}
        cites = outputs.get("citations") or []
        if not cites:
            return {
                "key": "citations",
                "score": 0,
                "comment": "answered without citations",
            }
        must = [t.lower() for t in reference_outputs.get("must_include", [])]
        terms = key_terms(reference_outputs)
        valid, notes = 0, []
        for c in cites:
            text, device = page_text(c["source_id"], c["page_number"])
            text = _norm(text)
            hits = [t for t in terms if t in text]
            ok = (
                device == reference_outputs.get("device_id")
                and all(t in text for t in must)
                and len(hits) >= max(1, len(terms) // 2)
            )
            valid += ok
            notes.append(
                f"p{c['page_number']}:{'ok' if ok else 'bad'}({len(hits)}/{len(terms)})"
            )
        return {
            "key": "citations",
            "score": valid / len(cites),
            "comment": " ".join(notes),
        }

    return citation_check


def citations(outputs: dict, reference_outputs: dict) -> dict:
    from hma.app import index

    return make_citation_check(index().page_text)(outputs, reference_outputs)


def diagram(outputs: dict, reference_outputs: dict) -> dict:
    """Diagram rows: the agent returned a page image and cited the diagram page."""
    expected = reference_outputs.get("diagram_origin")
    if not expected:
        return {"key": "diagram", "score": None, "comment": "not a diagram row"}
    cited = [c["origin"] for c in outputs.get("citations") or []]
    shown = bool(outputs.get("diagram_image_path"))
    ok = shown and expected in cited
    return {
        "key": "diagram",
        "score": int(ok),
        "comment": f"image {'shown' if shown else 'missing'}; cited {cited}, expected {expected}",
    }


# --- LLM judges ---------------------------------------------------------------
#
# Each judge is an openevals LLM-as-judge. A local judge model sometimes writes
# its analysis as prose and never calls the structured-output tool; openevals
# then raises TypeError (it indexes None). In present-008-a5fe464d that lost 8
# of 48 RAG verdicts. So a missing verdict is retried once another way: the
# same prompt with a typed schema, and if the judge still answers in prose, a
# short follow-up asking it to record the verdict its own analysis reached.
# What is still missing after that is recorded as a judge error, which the
# run reports by row instead of leaving it out of the average unnoticed.


class Verdict(BaseModel):
    """The verdict of an evaluation."""

    reasoning: str = Field(description="A short explanation of the verdict")
    score: bool = Field(
        description="True if the criteria in the prompt are met, false otherwise"
    )


RECORD_PROMPT = """You evaluated something and wrote the analysis below, but did not record a verdict.
Record the verdict that analysis reaches: score true if it concludes the criteria
were met, false if it concludes they were not.

Analysis:
{analysis}"""


def typed_verdict(llm, prompt: str) -> Verdict | None:
    """The retry. `llm` is the judge bound to Verdict with include_raw=True."""
    out = llm.invoke(prompt)
    if out.get("parsed") is not None:
        return out["parsed"]
    text = getattr(out.get("raw"), "content", "")
    if not isinstance(text, str) or not text.strip():
        return None
    return llm.invoke(RECORD_PROMPT.format(analysis=text)).get("parsed")


def run_judge(key: str, judge, retry) -> dict:
    """`judge()` is the openevals call; `retry()` returns a Verdict or None."""
    try:
        result = judge()
    except TypeError:  # openevals read a field of the verdict it didn't get
        result = None
    if result is not None:
        return {
            "key": key,
            "score": int(bool(result["score"])),
            "comment": result.get("comment"),
        }
    verdict = retry()
    if verdict is None:
        return {
            "key": key,
            "score": None,
            "comment": f"{JUDGE_ERROR}: no verdict from the judge after a retry",
        }
    return {
        "key": key,
        "score": int(verdict.score),
        "comment": f"(second attempt) {verdict.reasoning}",
    }


@cache
def _judge(prompt_name: str, key: str):
    from openevals import prompts
    from openevals.llm import create_llm_as_judge

    from hma.app import settings
    from hma.config import judge_model, structured_kwargs

    s = settings()
    return create_llm_as_judge(
        prompt=getattr(prompts, prompt_name),
        judge=judge_model(s),
        feedback_key=key,
        structured_output_kwargs=structured_kwargs(s.judge_model),
    )


@cache
def _typed_judge():
    from hma.app import settings
    from hma.config import structured

    return structured(settings().judge_model, Verdict, include_raw=True)


def _judged(prompt_name: str, key: str, **params) -> dict:
    """Score with the openevals prompt `prompt_name`, filled with `params`."""

    def retry():
        from openevals import prompts

        text = {
            k: v if isinstance(v, str) else json.dumps(v) for k, v in params.items()
        }
        return typed_verdict(
            _typed_judge(), getattr(prompts, prompt_name).format(**text)
        )

    return run_judge(key, lambda: _judge(prompt_name, key)(**params), retry)


def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge: is the answer right, compared with the reference answer?

    Rows whose reference is a refusal are left to the `refusal` evaluator: the
    judge marked a correct refusal "incomplete" when audited by hand.
    """
    if reference_outputs.get("outcome") == "refused":
        return {"key": "correctness", "score": None, "comment": "scored by refusal"}
    return _judged(
        "CORRECTNESS_PROMPT",
        "correctness",
        inputs={"question": inputs["question"]},
        outputs={"answer": outputs.get("answer", "")},
        reference_outputs={"answer": reference_outputs["answer"]},
    )


def groundedness(inputs: dict, outputs: dict) -> dict:
    """LLM-as-judge: does the answer stay within the retrieved text?

    Diagram answers are read off the page image, which this judge can't see,
    so it flags positions as unsupported (seen when audited by hand). Those rows
    are scored by `diagram` and `correctness` instead.
    """
    if outputs.get("diagram_image_path"):
        return {
            "key": "groundedness",
            "score": None,
            "comment": "answered from an image",
        }
    if outputs.get("outcome") != "answered" or not outputs.get("documents"):
        return {
            "key": "groundedness",
            "score": None,
            "comment": "no answer from documents",
        }
    return _judged(
        "RAG_GROUNDEDNESS_PROMPT",
        "groundedness",
        context="\n\n".join(outputs["documents"]),
        outputs=outputs["answer"],
    )


def retrieval_relevance(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge: is the retrieved text relevant to the question?

    Only rows the manuals can answer: for not-in-manual rows nothing relevant
    exists, so "irrelevant" is the correct retrieval, not a failure.
    """
    if outputs.get("diagram_image_path"):  # the image, not the text, holds the answer
        return {
            "key": "retrieval_relevance",
            "score": None,
            "comment": "answered from an image",
        }
    if reference_outputs.get("outcome") != "answered":
        return {
            "key": "retrieval_relevance",
            "score": None,
            "comment": "no relevant text exists",
        }
    if not outputs.get("documents"):
        return {
            "key": "retrieval_relevance",
            "score": 0,
            "comment": "nothing retrieved",
        }
    return _judged(
        "RAG_RETRIEVAL_RELEVANCE_PROMPT",
        "retrieval_relevance",
        inputs=inputs["question"],
        context="\n\n".join(outputs["documents"]),
    )


ANSWER = ["resolve_device", "retrieve", "grade"]
RETRY = ["rewrite", "retrieve", "grade"]
EXPECTED_PATHS = {
    "answered": [ANSWER + ["answer"]],
    "diagram": [ANSWER + ["diagram"]],
    "clarify": [["resolve_device", "__interrupt__"]],
    "not_in_home": [["resolve_device", "not_in_home"]],
    # no manual: refuse at once; with a manual: exactly two rewrites first
    "refused": [ANSWER + ["refuse"], ANSWER + RETRY + RETRY + ["refuse"]],
}


def trajectory(outputs: dict, reference_outputs: dict) -> dict:
    """Strict graph-trajectory match (agentevals) against the expected path(s).

    Answered rows must take the direct path, so a rewrite on an answerable
    question shows up as a trajectory miss even when the answer is right.
    """
    from agentevals.graph_trajectory.strict import graph_trajectory_strict_match

    steps = [u["node"] for u in outputs.get("node_updates") or []]
    kind = (
        "diagram"
        if reference_outputs.get("diagram_origin")
        else reference_outputs["outcome"]
    )
    for path in EXPECTED_PATHS[kind]:
        result = graph_trajectory_strict_match(
            outputs={"inputs": [], "results": [], "steps": [steps]},
            reference_outputs={"inputs": [], "results": [], "steps": [path]},
        )
        if result["score"]:
            return {"key": "trajectory", "score": 1, "comment": " -> ".join(steps)}
    return {"key": "trajectory", "score": 0, "comment": " -> ".join(steps)}


def refusal_names_search(outputs: dict, reference_outputs: dict) -> dict:
    """A refusal should name what the agent searched for, so the user can see
    what was tried and rephrase.

    Only refusals that searched: a device with no manual retrieves nothing,
    so there are no queries to list and the answer says that instead.
    """
    expected = reference_outputs.get("outcome")
    if expected != "refused":
        return {
            "key": "refusal_names_search",
            "score": None,
            "comment": "not a refusal",
        }
    if outputs.get("outcome") == "refused" and outputs.get("documents") == []:
        return {
            "key": "refusal_names_search",
            "score": None,
            "comment": "nothing was retrieved, so nothing to list",
        }
    answer = outputs.get("answer", "")
    ok = "searched for" in answer.lower()
    return {
        "key": "refusal_names_search",
        "score": int(ok),
        "comment": "names what was searched"
        if ok
        else "refusal doesn't say what it searched for",
    }
