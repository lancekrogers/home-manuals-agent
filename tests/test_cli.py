import shutil
from pathlib import Path

import pytest

from hma.cli import choose_device, main, project_location, show_diagram, source_kind

ROOT = Path(__file__).resolve().parents[1]

REQUEST = {
    "question": "Which device do you mean?",
    "candidates": ["sonos-roam", "sonos-roam-2"],
    "names": {"sonos-roam": "Sonos Roam", "sonos-roam-2": "Sonos Roam 2"},
}


def test_number_picks_candidate(capsys):
    assert (
        choose_device(REQUEST, read=lambda _: "2", interactive=True) == "sonos-roam-2"
    )
    out = capsys.readouterr().out
    assert (
        "1. Sonos Roam (sonos-roam)" in out and "2. Sonos Roam 2 (sonos-roam-2)" in out
    )


def test_invalid_input_reprompts(capsys):
    answers = iter(["9", "x", "1"])
    assert (
        choose_device(REQUEST, read=lambda _: next(answers), interactive=True)
        == "sonos-roam"
    )
    assert capsys.readouterr().out.count("Enter a number from 1 to 2.") == 2


def test_non_interactive_returns_none_and_says_how(capsys):
    assert choose_device(REQUEST, interactive=False) is None
    assert "--device" in capsys.readouterr().err


def test_source_kind_inference(tmp_path):
    (tmp_path / "shots").mkdir()
    assert source_kind("https://sonos.com/guides/roam") == "url"
    assert source_kind(str(tmp_path / "shots")) == "photo"
    assert source_kind("a.jpg,b.jpg") == "photo"
    assert source_kind("manuals/x/manual.pdf") == "pdf"


def test_show_diagram_prints_and_opens_on_request(capsys):
    opened = []
    show_diagram(
        "data/pages/x/p1.png",
        open_it=True,
        opener=lambda cmd, check: opened.append(cmd),
        platform="darwin",
    )
    assert "diagram: data/pages/x/p1.png" in capsys.readouterr().out
    assert opened == [["open", "data/pages/x/p1.png"]]
    show_diagram(None, open_it=True, opener=lambda cmd, check: opened.append(cmd))
    assert len(opened) == 1


def test_show_diagram_opener_follows_the_platform():
    opened = []
    show_diagram(
        "p1.png",
        open_it=True,
        opener=lambda cmd, check: opened.append(cmd),
        platform="linux",
    )
    assert opened == [["xdg-open", "p1.png"]]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project directory with the real registry; the shell is somewhere else."""
    home = tmp_path / "project"
    (home / "registry").mkdir(parents=True)
    shutil.copy(ROOT / "registry" / "home.yaml", home / "registry" / "home.yaml")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("HMA_HOME", str(home))
    monkeypatch.chdir(elsewhere)
    return home


def test_unknown_device_exits_1_and_lists_known_ids(project, capsys):
    assert main(["ask", "Wi-Fi?", "--device", "not-a-device"]) == 1
    err = capsys.readouterr().err
    assert "unknown device 'not-a-device'" in err and "hue-bridge" in err


def test_model_server_unreachable_is_one_line_with_a_next_step(
    project, capsys, monkeypatch
):
    class Down:
        def stream(self, *args, **kwargs):
            raise ConnectionError("Failed to connect to Ollama")

    monkeypatch.setattr("hma.app.qa_graph", lambda **kwargs: Down())
    assert main(["ask", "Wi-Fi?", "--device", "hue-bridge"]) == 1
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    assert "Failed to connect to Ollama" in err and "just smoke" in err


def test_unexpected_errors_are_not_swallowed(project, monkeypatch):
    class Broken:
        def stream(self, *args, **kwargs):
            raise KeyError("a bug")

    monkeypatch.setattr("hma.app.qa_graph", lambda **kwargs: Broken())
    with pytest.raises(KeyError):
        main(["ask", "Wi-Fi?", "--device", "hue-bridge"])


def test_paths_given_on_the_command_line_are_read_from_the_shell_directory(tmp_path):
    home, shell = tmp_path / "project", tmp_path / "project" / "manuals" / "x"
    shell.mkdir(parents=True)
    outside = tmp_path / "downloads"
    outside.mkdir()
    assert project_location("guide.pdf", shell, home) == "manuals/x/guide.pdf"
    assert project_location("guide.pdf", outside, home) == str(outside / "guide.pdf")
    assert project_location("a.jpg, b.jpg", shell, home) == (
        "manuals/x/a.jpg,manuals/x/b.jpg"
    )
    assert project_location("https://x.test/a.pdf", outside, home) == (
        "https://x.test/a.pdf"
    )


FINAL = {
    "question": "Which Wi-Fi band?",
    "device_id": "hue-bridge",
    "answer": "2.4GHz.",
    "citations": [{"source_id": "s1", "origin": "m.pdf#p5", "page_number": 5}],
    "outcome": "answered",
}


class OneAnswer:
    """A graph that answers at once, the way the CLI reads it."""

    def stream(self, payload, config, stream_mode):
        yield {"resolve_device": {}}
        yield {"retrieve": {"documents": []}}
        yield {"answer": FINAL}

    def get_state(self, config):
        from types import SimpleNamespace

        return SimpleNamespace(values=FINAL)


def test_each_question_is_logged_for_later_promotion(project, monkeypatch, capsys):
    import json

    monkeypatch.setattr("hma.app.qa_graph", lambda **kwargs: OneAnswer())
    monkeypatch.setattr("hma.cli.asks_path", lambda: project / "data" / "asks.jsonl")
    assert main(["ask", "Which Wi-Fi band?"]) == 0
    assert main(["ask", "Which Wi-Fi band?", "--device", "hue-bridge"]) == 0
    first, second = [
        json.loads(line)
        for line in (project / "data" / "asks.jsonl").read_text().splitlines()
    ]
    assert first["question"] == "Which Wi-Fi band?" and first["device_given"] is None
    assert first["device_id"] == "hue-bridge" and first["outcome"] == "answered"
    assert first["path"] == ["resolve_device", "retrieve", "answer"]
    assert first["citations"] == [{"origin": "m.pdf#p5", "page_number": 5}]
    assert second["device_given"] == "hue-bridge"


def test_promoted_question_is_a_draft_row_that_still_needs_review(project):
    from evals.promote import draft_row

    logged = {
        "question": "Which Wi-Fi band?",
        "device_given": None,
        "device_id": "hue-bridge",
        "outcome": "answered",
        "answer": "2.4GHz.",
        "citations": [{"origin": "m.pdf#p5", "page_number": 5}],
        "path": ["resolve_device", "retrieve", "grade", "answer"],
    }
    row = draft_row(logged)
    assert row["inputs"] == {"question": "Which Wi-Fi band?"}
    assert row["outputs"]["answer"] == "2.4GHz." and row["outputs"]["citations"]
    assert row["metadata"]["checked_by"].startswith("unreviewed")
    assert row["metadata"]["category"] == "TODO"
    pinned = draft_row({**logged, "device_given": "hue-bridge"})
    assert pinned["inputs"]["device_id"] == "hue-bridge"


def test_add_device_writes_the_registry(project, capsys):
    from hma.registry import load_registry

    code = main(
        [
            "add-device",
            "hall-thermostat",
            "--name",
            "Nest Learning Thermostat",
            "--type",
            "thermostat",
            "--manufacturer",
            "Google",
            "--model",
            "T3007ES",
            "--alias",
            "thermostat",
            "--alias",
            "nest",
            "--room",
            "Hallway",
        ]
    )
    assert code == 0 and "just add-source hall-thermostat" in capsys.readouterr().out
    added = load_registry(project / "registry" / "home.yaml", check_files=False).get(
        "hall-thermostat"
    )
    assert added.aliases == ["thermostat", "nest"] and added.room == "Hallway"


def test_add_device_that_collides_exits_1_and_changes_nothing(project, capsys):
    before = (project / "registry" / "home.yaml").read_text()
    args = ["--name", "X", "--type", "hub", "--manufacturer", "M", "--model", "M1"]
    assert main(["add-device", "hue-bridge", *args]) == 1
    assert main(["add-device", "new-hub", *args, "--alias", "hue bridge"]) == 1
    err = capsys.readouterr().err
    assert "already exists" in err and "already means hue-bridge" in err
    assert (project / "registry" / "home.yaml").read_text() == before


def test_add_source_without_sources_says_how_to_add_one(project, capsys):
    assert main(["add-source", "symfonisk-table-lamp"]) == 1
    assert "just add-source symfonisk-table-lamp <PDF path" in capsys.readouterr().err
