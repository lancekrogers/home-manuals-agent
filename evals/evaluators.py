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
