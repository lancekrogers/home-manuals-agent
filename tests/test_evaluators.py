import pytest

from evals.evaluators import device_resolution, must_include, refusal
from evals.run import summary


def test_all_terms_present_case_and_space_insensitive():
    r = must_include(
        {"answer": "Use a 2.4GHz  network. See the USER guide."},
        {"must_include": ["2.4", "User Guide"]},
    )
    assert r["score"] == 1


def test_missing_term_fails_and_names_it():
    r = must_include({"answer": "Use your 5GHz network"}, {"must_include": ["2.4"]})
    assert r["score"] == 0 and "2.4" in r["comment"]


def test_row_without_terms_is_skipped():
    assert must_include({"answer": "x"}, {"answer": "y"})["score"] is None


def test_empty_answer_fails():
    assert must_include({}, {"must_include": ["power"]})["score"] == 0


def test_summary_ignores_skipped_scores():
    rows = [
        {"scores": {"must_include": 1, "correctness": 0}},
        {"scores": {"must_include": None, "correctness": 1}},
    ]
    assert summary(rows) == {"must_include": (1.0, 1), "correctness": (0.5, 2)}


CLARIFY = {"outcome": "clarify", "device_id": None, "candidates": ["a", "b"]}


@pytest.mark.parametrize(
    ("outputs", "reference", "score"),
    [
        (
            {"outcome": "answered", "device_id": "a"},
            {"outcome": "answered", "device_id": "a"},
            1,
        ),
        (
            {"outcome": "answered", "device_id": "b"},
            {"outcome": "answered", "device_id": "a"},
            0,
        ),
        ({"outcome": "clarify", "candidates": ["b", "a"]}, CLARIFY, 1),
        ({"outcome": "clarify", "candidates": ["a"]}, CLARIFY, 0),
        ({"outcome": "answered", "device_id": "a"}, CLARIFY, 0),
        ({"outcome": "not_in_home"}, {"outcome": "not_in_home", "device_id": None}, 1),
        (
            {"outcome": "refused", "device_id": "a"},
            {"outcome": "refused", "device_id": "a"},
            1,
        ),
    ],
)
def test_device_resolution(outputs, reference, score):
    assert device_resolution(outputs, reference)["score"] == score


@pytest.mark.parametrize(
    ("got", "expected", "score"),
    [
        ("refused", "refused", 1),
        ("answered", "refused", 0),
        ("refused", "answered", 0),
        ("answered", "answered", 1),
        ("answered", "clarify", None),
        ("answered", "not_in_home", None),
    ],
)
def test_refusal(got, expected, score):
    assert refusal({"outcome": got}, {"outcome": expected})["score"] == score


def test_refusal_without_outcome_fails():
    assert refusal({}, {"outcome": "answered"})["score"] == 0
