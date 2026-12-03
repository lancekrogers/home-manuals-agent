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
    "follow-up",  # the row's inputs carry the earlier turns as `history`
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
def test_every_row_says_who_checked_it(row):
    """A promoted draft ("unreviewed ...") can't land in the dataset as it is."""
    assert row["metadata"]["checked_by"].startswith(("agent", "human"))


@pytest.mark.parametrize("row", ROWS, ids=_ids(ROWS))
def test_answered_rows_cite_pages(row):
    out = row["outputs"]
    if out["outcome"] == "answered":
        assert out["citations"], "answered rows need at least one citation"
        for cite in out["citations"]:
            if (
                ".pdf#" in cite["origin"]
            ):  # web origins end in #slug, photos are file names
                assert cite["origin"].endswith(f"#p{cite['page_number']}")


@pytest.mark.parametrize("row", ROWS, ids=_ids(ROWS))
def test_must_include_terms_are_in_the_reference(row):
    answer = row["outputs"]["answer"].lower()
    for term in row["outputs"].get("must_include", []):
        assert term.lower() in answer, f"{term!r} missing from reference answer"


@pytest.mark.parametrize("row", ROWS, ids=_ids(ROWS))
def test_clarify_rows_list_candidates_and_others_name_a_device(row):
    out = row["outputs"]
    if out["outcome"] == "clarify":
        assert len(out["candidates"]) >= 2 and out["device_id"] is None
    elif out["outcome"] == "not_in_home":
        assert out["device_id"] is None
    else:
        assert out["device_id"]


def test_reference_devices_exist_in_registry():
    from hma.registry import load_registry

    known = {
        d.id for d in load_registry(ROOT / "registry" / "home.yaml", check_files=False)
    }
    for row in ROWS:
        out = row["outputs"]
        for device in [out["device_id"], *out.get("candidates", [])]:
            assert device is None or device in known, device


def test_rows_can_be_loaded_for_one_device():
    from evals.dataset import load_rows

    blinds = load_rows("full", device="graywind-blinds")
    assert len(blinds) >= 15
    assert {r["outputs"]["device_id"] for r in blinds} == {"graywind-blinds"}
    assert load_rows("full", device="no-such-device") == []
    follow_ups = load_rows("full", category="follow-up")
    assert follow_ups and all("history" in r["inputs"] for r in follow_ups)
    assert load_rows("full", category="follow-up", device="graywind-blinds") == []


def test_expected_devices_are_registered():
    from hma.registry import load_registry

    registry = load_registry(ROOT / "registry" / "home.yaml", check_files=False)
    expected = {r["outputs"].get("device_id") for r in ROWS} - {None}
    for row in ROWS:
        expected.update(row["outputs"].get("candidates") or [])
    assert sorted(d for d in expected if d not in registry) == []


@pytest.mark.parametrize("row", ROWS, ids=_ids(ROWS))
def test_follow_up_rows_and_only_they_carry_history(row):
    history = row["inputs"].get("history")
    assert bool(history) == (row["metadata"]["category"] == "follow-up")
    for turn in history or []:
        assert set(turn) == {"question", "device_id", "outcome", "answer"}
        assert turn["outcome"] in OUTCOMES and turn["question"].strip()


# --- rows a clone cannot run ---------------------------------------------------


def _home(tmp_path, sources):
    from hma.registry import Device, Registry, Source

    def device(name, kinds):
        made = [
            Source(type=kind, location=f"{name}.{kind}", added="2026-12-03", url=url)
            for kind, url in kinds
        ]
        return Device(
            id=name,
            name=name,
            type="thing",
            manufacturer="Acme",
            model="1",
            sources=made,
        )

    return Registry([device(name, kinds) for name, kinds in sources.items()])


def test_only_an_unindexed_device_with_no_fetchable_manual_is_unavailable(tmp_path):
    from evals.dataset import unavailable_devices

    home = _home(
        tmp_path,
        {
            "blinds": [("pdf", None)],  # exists only where it was added
            "bridge": [("web", None)],  # a web page can be fetched again
            "light": [("pdf", "https://example.com/light.pdf")],
            "speaker": [("photo", None), ("web", None)],
            "lamp": [],  # no manual: its rows expect a refusal
            "fan": [("pdf", None)],
        },
    )
    assert unavailable_devices(home, indexed={"fan"}) == ["blinds"]
    assert unavailable_devices(home, indexed={"fan", "blinds"}) == []


def test_rows_for_an_unavailable_device_are_set_aside_not_dropped_silently():
    from evals.dataset import set_aside

    rows = [
        {"inputs": {"question": "a"}, "outputs": {"device_id": "blinds"}},
        {"inputs": {"question": "b"}, "outputs": {"device_id": "bridge"}},
        {"inputs": {"question": "c"}, "outputs": {"device_id": None}},
    ]
    kept, skipped = set_aside(rows, ["blinds"])
    assert [r["inputs"]["question"] for r in kept] == ["b", "c"]
    assert [r["inputs"]["question"] for r in skipped] == ["a"]
    assert set_aside(rows, []) == (rows, [])
