"""Thin-slice evals under pytest (@pytest.mark.langsmith). Calls real models.

    just eval-pytest

Offline (D006) the LangSmith plugin logs nothing (LANGSMITH_TEST_TRACKING=false
via conftest.py); online each test becomes an experiment row. Only the code
evaluator is asserted, so the suite stays meaningful without being flaky:
correctness is logged as feedback, not asserted.
"""

import pytest
from langsmith import testing as t

from evals.dataset import load_rows
from evals.evaluators import correctness, must_include
from evals.target import run_qa

ROWS = load_rows("thin")


@pytest.mark.langsmith
@pytest.mark.parametrize("row", ROWS, ids=[r["inputs"]["question"][:40] for r in ROWS])
def test_thin_slice_row(row):
    t.log_inputs(row["inputs"])
    t.log_reference_outputs(row["outputs"])
    outputs = run_qa(row["inputs"])
    t.log_outputs({k: outputs[k] for k in ("answer", "citations", "outcome")})

    verdict = correctness(row["inputs"], outputs, row["outputs"])
    t.log_feedback(key="correctness", score=verdict["score"])

    exact = must_include(outputs, row["outputs"])
    if exact["score"] is not None:
        t.log_feedback(key="must_include", score=exact["score"])
        if row["metadata"]["category"] == "troubleshooting":
            assert exact["score"] == 1, exact["comment"]
