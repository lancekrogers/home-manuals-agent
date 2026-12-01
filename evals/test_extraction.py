"""Extraction-quality evals under pytest (005_01). Offline: uses the vision
cache and web snapshots; a cache miss skips with the reason."""

import pytest
from langsmith import testing as t

from evals.extraction_quality import extracted_text, load_cases, score
from hma.app import settings

CASES = load_cases()


@pytest.mark.langsmith
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_extractor_recovers_page_text(case):
    s = settings()
    try:
        text = extracted_text(
            case, vision_model=s.vision_model, data_dir=s.data_dir, mode="default"
        )
    except (LookupError, FileNotFoundError) as err:
        pytest.skip(f"not extracted yet: {err}")
    result = score(text, case["lines"])
    t.log_inputs({"case": case["id"], "type": case["type"]})
    t.log_outputs({"missed": result["missed"]})
    t.log_feedback(key="extraction_line_recall", score=result["score"])
    assert result["score"] >= 0.9, result["missed"]
