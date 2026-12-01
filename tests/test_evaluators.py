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
        {"answer": "I don't have it. I searched for: x and y.", "outcome": "refused"},
        {"outcome": "refused"},
    )
    assert passed["score"] == 1 and "searched" in passed["comment"]

    failed = refusal_names_search(
        {"answer": "refused without explanation", "outcome": "refused"},
        {"outcome": "refused"},
    )
    assert failed["score"] == 0 and "doesn't say" in failed["comment"]

    skipped = refusal_names_search(
        {"answer": "ok", "outcome": "answered"}, {"outcome": "answered"}
    )
    assert skipped["score"] is None
