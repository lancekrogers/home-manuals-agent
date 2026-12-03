"""Comparing two experiment files, and the checks that make `just eval` fail."""

import json

import pytest

from evals.compare import (
    check,
    compare,
    is_error,
    load_experiment,
    main,
    misses,
    render,
    summarize,
)


def row(question, scores, comments=None, outcome="answered"):
    return {
        "inputs": {"question": question},
        "metadata": {"category": "spec"},
        "outputs": {"outcome": outcome},
        "scores": scores,
        "comments": comments or {},
    }


JUDGE_CRASH = "TypeError(\"'NoneType' object is not subscriptable\")"
A = [
    row("q1", {"correctness": 1, "citations": 1.0, "diagram": None}),
    row("q2", {"correctness": 0, "citations": 0.5, "diagram": None}),
    row("q3", {"correctness": 1, "citations": 1.0, "diagram": None}),
    row("only-a", {"correctness": 1}),
]
B = [
    row("q1", {"correctness": 0, "citations": 1.0, "names": 1}),
    row("q2", {"correctness": 1, "citations": 1.0, "names": None}),
    row("q3", {"correctness": None, "citations": 1.0}, {"correctness": JUDGE_CRASH}),
    row("only-b", {"correctness": 1}),
]


def test_errors_are_told_apart_from_skips():
    assert is_error(None, JUDGE_CRASH)
    assert is_error(None, "judge error: no verdict after a retry")
    assert not is_error(None, "not a diagram row")
    assert not is_error(None, None)
    assert not is_error(0, JUDGE_CRASH)


def test_summarize_counts_scores_and_errors_separately():
    stats = summarize(B)
    assert stats["correctness"].mean == pytest.approx(2 / 3)
    assert (stats["correctness"].count, stats["correctness"].errors) == (3, 1)
    assert stats["names"].count == 1  # the skipped row is not counted


def test_compare_reports_flips_lost_verdicts_and_one_sided_rows():
    result = compare(A, B)
    assert result.only_a == ["only-a"] and result.only_b == ["only-b"]
    assert result.shared == 3
    assert [(c.question, c.evaluator) for c in result.pass_to_fail] == [
        ("q1", "correctness")
    ]
    assert {(c.question, c.evaluator) for c in result.fail_to_pass} == {
        ("q2", "correctness"),
        ("q2", "citations"),  # 0.5 is a fail, 1.0 a pass
    }
    assert [(c.question, c.evaluator, c.before) for c in result.lost] == [
        ("q3", "correctness", 1)
    ]
    assert result.evaluators_only_a == ["diagram"]
    assert result.evaluators_only_b == ["names"]


def test_render_names_every_difference():
    text = render("a", A, "b", B)
    for expected in (
        "rows: 3 in both, 1 only in a, 1 only in b",
        "pass -> fail (1)",
        "fail -> pass (2)",
        "lost to an error (1)",
        "only in b: names",
        "only-a",
    ):
        assert expected in text


def test_a_crashed_row_is_reported_not_skipped():
    crashed = [row("q1", {"correctness": 0}, outcome=None)]
    assert check(crashed, {}) == ["1 row(s) ended without an outcome: q1"]


def test_check_names_evaluators_below_their_threshold():
    problems = check(B, {"correctness": 0.9, "citations": 1.0, "absent": 1.0})
    assert problems == ["correctness: 0.67 is below the threshold 0.90 (3 rows)"]


def test_check_passes_at_the_threshold():
    assert check(A[:1], {"correctness": 1.0, "citations": 1.0}) == []


@pytest.fixture
def experiments(tmp_path):
    for name, rows in (("run-a", A), ("run-b", B)):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    return tmp_path


def test_load_by_name_path_or_unique_prefix(experiments):
    assert len(load_experiment("run-a", experiments)[1]) == 4
    assert load_experiment(str(experiments / "run-b.jsonl"), experiments)[0] == "run-b"
    with pytest.raises(FileNotFoundError, match="run-a, run-b"):
        load_experiment("run", experiments)  # ambiguous prefix lists the matches
    with pytest.raises(FileNotFoundError, match="no experiment"):
        load_experiment("nope", experiments)


def test_compare_command_exits_1_on_a_regression(experiments, capsys):
    assert main(["run-a", "run-b", "--dir", str(experiments)]) == 1
    assert "pass -> fail (1)" in capsys.readouterr().out
    assert main(["run-a", "run-a", "--dir", str(experiments)]) == 0


def test_misses_are_grouped_by_category_with_the_evaluators_that_failed():
    rows = [
        row("ok", {"correctness": 1, "citations": 1.0, "diagram": None}),
        row("half-cited", {"correctness": 1, "citations": 0.5}),
        {
            **row("wrong", {"correctness": 0, "trajectory": 0}),
            "metadata": {"category": "procedure"},
        },
        row("judge crashed", {"correctness": None}, {"correctness": JUDGE_CRASH}),
    ]
    assert misses(rows) == {
        "spec": [("half-cited", ["citations"])],
        "procedure": [("wrong", ["correctness", "trajectory"])],
    }
    shown = render("a", rows, "b", rows)
    assert "misses in b, by category (2 of 4 rows)" in shown
    assert "  procedure (1)" in shown and "    correctness, trajectory: wrong" in shown
