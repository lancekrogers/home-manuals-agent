"""Evaluators. Code checks first; LLM judges use HMA_JUDGE_MODEL (another family)."""

from __future__ import annotations

import re
from functools import cache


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


@cache
def _correctness_judge():
    from openevals.llm import create_llm_as_judge
    from openevals.prompts import CORRECTNESS_PROMPT

    from hma.app import settings
    from hma.config import judge_model, structured_kwargs

    s = settings()
    return create_llm_as_judge(
        prompt=CORRECTNESS_PROMPT,
        judge=judge_model(s),
        feedback_key="correctness",
        structured_output_kwargs=structured_kwargs(s.judge_model),
    )


def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-judge: is the answer right, compared with the reference answer?"""
    result = _correctness_judge()(
        inputs={"question": inputs["question"]},
        outputs={"answer": outputs.get("answer", "")},
        reference_outputs={"answer": reference_outputs["answer"]},
    )
    return {
        "key": "correctness",
        "score": int(bool(result["score"])),
        "comment": result.get("comment"),
    }
