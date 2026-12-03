import pytest

from evals.evaluators import (
    device_resolution,
    diagram,
    key_terms,
    make_citation_check,
    must_include,
    refusal,
    trajectory,
)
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


def run_main(monkeypatch, rows, tmp_path, thresholds):
    from evals import run

    path = tmp_path / "thresholds.yaml"
    path.write_text("\n".join(f"{k}: {v}" for k, v in thresholds.items()))
    monkeypatch.setattr(run, "run", lambda split, prefix, device=None: ("fake-1", rows))
    return run.main(["--split", "thin", "--thresholds", str(path)])


def scored(question, scores, outcome="answered", comments=None):
    return {
        "inputs": {"question": question},
        "metadata": {"category": "spec"},
        "outputs": {"outcome": outcome},
        "scores": scores,
        "comments": comments or {},
    }


def test_eval_run_exits_0_when_every_threshold_holds(monkeypatch, tmp_path, capsys):
    rows = [scored("q1", {"correctness": 1}), scored("q2", {"correctness": 1})]
    assert run_main(monkeypatch, rows, tmp_path, {"correctness": 0.9}) == 0
    assert "all thresholds met" in capsys.readouterr().out


def test_eval_run_exits_1_below_a_threshold(monkeypatch, tmp_path, capsys):
    rows = [scored("q1", {"correctness": 1}), scored("q2", {"correctness": 0})]
    assert run_main(monkeypatch, rows, tmp_path, {"correctness": 0.9}) == 1
    assert "correctness: 0.50 is below the threshold 0.90" in capsys.readouterr().out


def test_eval_run_exits_1_when_a_row_has_no_outcome(monkeypatch, tmp_path, capsys):
    rows = [scored("q1", {"correctness": 1}, outcome=None)]
    assert run_main(monkeypatch, rows, tmp_path, {"correctness": 0.9}) == 1
    assert "without an outcome: q1" in capsys.readouterr().out


def test_eval_run_reports_judge_errors_by_row(monkeypatch, tmp_path, capsys):
    rows = [
        scored("q1", {"correctness": 1}),
        scored(
            "which row broke",
            {"correctness": None},
            comments={"correctness": "judge error: no verdict after a retry"},
        ),
    ]
    assert run_main(monkeypatch, rows, tmp_path, {"correctness": 0.9}) == 0
    out = capsys.readouterr().out
    assert "judge errors: 1" in out and "which row broke" in out


class Verdicts:
    """A judge bound to Verdict with include_raw: returns scripted replies."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def reply(parsed=None, text=""):
    from types import SimpleNamespace

    return {"parsed": parsed, "raw": SimpleNamespace(content=text)}


def no_verdict():
    raise TypeError("'NoneType' object is not subscriptable")  # what openevals raises


def test_judge_verdict_is_used_as_is():
    from evals.evaluators import run_judge

    out = run_judge("k", lambda: {"score": True, "comment": "fine"}, lambda: 1 / 0)
    assert out == {"key": "k", "score": 1, "comment": "fine"}


def test_judge_without_verdict_is_retried_once_with_a_typed_schema():
    from evals.evaluators import Verdict, run_judge, typed_verdict

    llm = Verdicts(reply(Verdict(reasoning="supported", score=True)))
    out = run_judge("k", no_verdict, lambda: typed_verdict(llm, "the prompt"))
    assert out["score"] == 1 and "supported" in out["comment"]
    assert llm.prompts == ["the prompt"]


def test_judge_that_answers_in_prose_is_asked_to_record_its_verdict():
    from evals.evaluators import Verdict, run_judge, typed_verdict

    llm = Verdicts(
        reply(text="Analysis... the context is highly relevant."),
        reply(Verdict(reasoning="relevant", score=True)),
    )
    out = run_judge("k", no_verdict, lambda: typed_verdict(llm, "the prompt"))
    assert out["score"] == 1
    assert "the context is highly relevant" in llm.prompts[1]


def test_judge_that_never_gives_a_verdict_is_recorded_as_an_error():
    from evals.compare import is_error
    from evals.evaluators import run_judge, typed_verdict

    for llm in (Verdicts(reply()), Verdicts(reply(text="prose"), reply())):
        out = run_judge("k", no_verdict, lambda llm=llm: typed_verdict(llm, "p"))
        assert out["score"] is None and is_error(out["score"], out["comment"])


def test_judge_bugs_are_not_mistaken_for_missing_verdicts():
    from evals.evaluators import run_judge

    def broken():
        raise KeyError("a bug")

    with pytest.raises(KeyError):
        run_judge("k", broken, lambda: None)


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


PAGES = {
    ("s", 6): (
        "Ensure that your Wi-Fi router is 2.4GHz capable (5GHz is not supported).",
        "light",
    ),
    ("s", 3): ("Safety instructions. Do not disassemble.", "light"),
    ("t", 6): ("Ensure that your Wi-Fi router is 2.4GHz capable.", "speaker"),
}
REF = {
    "outcome": "answered",
    "device_id": "light",
    "answer": "It needs a 2.4GHz Wi-Fi router; 5GHz is not supported.",
    "must_include": ["2.4"],
}
check = make_citation_check(lambda s, p: PAGES.get((s, p), ("", None)))


def cite(source, page):
    return {"source_id": source, "page_number": page, "origin": f"x#p{page}"}


def test_citation_on_supporting_page_is_valid():
    assert (
        check({"outcome": "answered", "citations": [cite("s", 6)]}, REF)["score"] == 1
    )


def test_half_valid_citations_score_half():
    out = {"outcome": "answered", "citations": [cite("s", 6), cite("s", 3)]}
    assert check(out, REF)["score"] == 0.5


def test_page_from_another_device_is_invalid():
    assert (
        check({"outcome": "answered", "citations": [cite("t", 6)]}, REF)["score"] == 0
    )


def test_answered_without_citations_scores_zero_and_refusals_skip():
    assert check({"outcome": "answered", "citations": []}, REF)["score"] == 0
    assert check({"outcome": "refused"}, REF)["score"] is None


def test_key_terms_use_first_sentence_and_must_include():
    assert key_terms(REF)[:3] == ["2.4", "needs", "2.4ghz"]


def test_diagram_evaluator():
    ref = {"diagram_origin": "roam2.pdf#p1"}
    good = {
        "diagram_image_path": "data/pages/x/p1.png",
        "citations": [{"origin": "roam2.pdf#p1"}],
    }
    assert diagram(good, ref)["score"] == 1
    assert diagram({**good, "diagram_image_path": None}, ref)["score"] == 0
    assert diagram({**good, "citations": [{"origin": "x#p2"}]}, ref)["score"] == 0
    assert diagram(good, {"answer": "x"})["score"] is None


def steps(*nodes):
    return {"node_updates": [{"node": n} for n in nodes]}


@pytest.mark.parametrize(
    ("nodes", "reference", "score"),
    [
        (("resolve_device", "retrieve", "grade", "answer"), {"outcome": "answered"}, 1),
        (
            (
                "resolve_device",
                "retrieve",
                "grade",
                "rewrite",
                "retrieve",
                "grade",
                "answer",
            ),
            {"outcome": "answered"},
            0,
        ),
        (("resolve_device", "__interrupt__"), {"outcome": "clarify"}, 1),
        (("resolve_device", "not_in_home"), {"outcome": "not_in_home"}, 1),
        (("resolve_device", "retrieve", "grade", "refuse"), {"outcome": "refused"}, 1),
        (
            (
                "resolve_device",
                "retrieve",
                "grade",
                "rewrite",
                "retrieve",
                "grade",
                "rewrite",
                "retrieve",
                "grade",
                "refuse",
            ),
            {"outcome": "refused"},
            1,
        ),
        (
            (
                "resolve_device",
                "retrieve",
                "grade",
                "rewrite",
                "retrieve",
                "grade",
                "refuse",
            ),
            {"outcome": "refused"},
            0,
        ),
        (
            ("resolve_device", "retrieve", "grade", "diagram"),
            {"outcome": "answered", "diagram_origin": "x"},
            1,
        ),
        (
            ("resolve_device", "retrieve", "grade", "answer"),
            {"outcome": "answered", "diagram_origin": "x"},
            0,
        ),
    ],
)
def test_trajectory(nodes, reference, score):
    assert trajectory(steps(*nodes), reference)["score"] == score


def test_retrieval_relevance_skips_rows_without_relevant_text():
    from evals.evaluators import retrieval_relevance

    out = {"documents": ["specs table"]}
    assert (
        retrieval_relevance({"question": "watts?"}, out, {"outcome": "refused"})[
            "score"
        ]
        is None
    )
    assert (
        retrieval_relevance(
            {"question": "x"}, {"documents": []}, {"outcome": "answered"}
        )["score"]
        == 0
    )


def test_judges_skip_rows_they_cannot_score():
    from evals.evaluators import correctness, groundedness, retrieval_relevance

    image_answer = {
        "outcome": "answered",
        "documents": ["x"],
        "diagram_image_path": "p1.png",
    }
    assert groundedness({"question": "q"}, image_answer)["score"] is None
    assert (
        retrieval_relevance({"question": "q"}, image_answer, {"outcome": "answered"})[
            "score"
        ]
        is None
    )
    assert (
        correctness(
            {"question": "q"}, {"answer": "no"}, {"outcome": "refused", "answer": "x"}
        )["score"]
        is None
    )


def test_refusal_names_search():
    from evals.evaluators import refusal_names_search

    passed = refusal_names_search(
        {
            "answer": "I don't have it. I searched for: x and y.",
            "outcome": "refused",
            "documents": ["page text"],
        },
        {"outcome": "refused"},
    )
    assert passed["score"] == 1 and "searched" in passed["comment"]

    failed = refusal_names_search(
        {
            "answer": "refused without explanation",
            "outcome": "refused",
            "documents": ["page text"],
        },
        {"outcome": "refused"},
    )
    assert failed["score"] == 0 and "doesn't say" in failed["comment"]

    skipped = refusal_names_search(
        {"answer": "ok", "outcome": "answered"}, {"outcome": "answered"}
    )
    assert skipped["score"] is None


def test_refusal_names_search_skips_refusals_that_never_searched():
    """No manual means nothing was retrieved, so there are no queries to list."""
    from evals.evaluators import refusal_names_search

    no_manual = refusal_names_search(
        {
            "answer": "I don't have a manual for it.",
            "outcome": "refused",
            "documents": [],
        },
        {"outcome": "refused"},
    )
    assert no_manual["score"] is None and "nothing" in no_manual["comment"]
