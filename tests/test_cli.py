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
    assert source_kind("https://sonos.com/guides/roam") == "web"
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
