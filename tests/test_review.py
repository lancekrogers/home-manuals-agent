"""Sampling rows for human review and recording the result."""

import json
from datetime import date

import pytest

from evals.dataset import row_key
from evals.review import mark, sample


def rows(n, category="spec", checked="agent, against rendered page images"):
    return [
        {
            "inputs": {"question": f"{category} question {i}"},
            "outputs": {"answer": "a", "outcome": "answered"},
            "metadata": {"category": category, "split": "full", "checked_by": checked},
        }
        for i in range(n)
    ]


def test_sample_is_repeatable_and_spread_over_categories():
    data = rows(6, "spec") + rows(6, "procedure") + rows(1, "diagram")
    picked = sample(data, 5)
    assert picked == sample(data, 5)
    categories = [r["metadata"]["category"] for r in picked]
    assert categories.count("diagram") == 1 and categories.count("spec") == 2


def test_sample_leaves_out_rows_a_person_already_checked():
    data = rows(2) + rows(
        3, "procedure", checked="human (Sam, 2026-12-03), against the cited page"
    )
    assert len(sample(data, 10)) == 2


def test_mark_rewrites_only_that_row(tmp_path):
    data = rows(3)
    path = tmp_path / "dataset.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in data))
    question = mark(path, row_key(data[1]), "Sam", today=date(2026, 12, 3))
    assert question == "spec question 1"
    after = [json.loads(line) for line in path.read_text().splitlines()]
    assert after[1]["metadata"]["checked_by"] == (
        "human (Sam, 2026-12-03), against the cited page"
    )
    assert after[0] == data[0] and after[2] == data[2]
    with pytest.raises(KeyError):
        mark(path, "nope", "Sam")
