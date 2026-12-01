from hma.cli import choose_device, source_kind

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
