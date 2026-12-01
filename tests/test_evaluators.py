from evals.evaluators import must_include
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
