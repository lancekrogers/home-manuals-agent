"""The eval dataset is the spec, so it must be internally consistent."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROWS = [
    json.loads(line)
    for line in (ROOT / "evals" / "dataset.jsonl").read_text().splitlines()
    if line.strip()
]
CATEGORIES = {
    "troubleshooting",
    "procedure",
    "spec",
    "diagram",
    "ambiguous-device",
    "not-in-home",
    "not-in-manual",
}
OUTCOMES = {"answered", "clarify", "not_in_home", "refused"}


def _ids(rows):
    return [r["inputs"]["question"][:40] for r in rows]


def test_questions_are_unique():
    questions = [r["inputs"]["question"] for r in ROWS]
    assert len(questions) == len(set(questions))


@pytest.mark.parametrize("row", ROWS, ids=_ids(ROWS))
def test_row_shape(row):
    assert row["metadata"]["category"] in CATEGORIES
    assert row["metadata"]["split"] in {"thin", "full"}
    assert row["outputs"]["outcome"] in OUTCOMES
    assert row["outputs"]["answer"].strip()


@pytest.mark.parametrize("row", ROWS, ids=_ids(ROWS))
def test_answered_rows_cite_pages(row):
    out = row["outputs"]
    if out["outcome"] == "answered":
        assert out["citations"], "answered rows need at least one citation"
        for cite in out["citations"]:
            assert cite["origin"].endswith(f"#p{cite['page_number']}")


@pytest.mark.parametrize("row", ROWS, ids=_ids(ROWS))
def test_must_include_terms_are_in_the_reference(row):
    answer = row["outputs"]["answer"].lower()
    for term in row["outputs"].get("must_include", []):
        assert term.lower() in answer, f"{term!r} missing from reference answer"
