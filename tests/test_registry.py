import pytest

from hma.registry import Registry, RegistryError, Source, load_registry

HOME = load_registry(check_files=False)


def ids(devices):
    return sorted(d.id for d in devices)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("My Roam 2 is flashing green", ["sonos-roam-2"]),
        ("The Roam won't pair", ["sonos-roam", "sonos-roam-2"]),
        ("the light won't turn on", ["govee-ceiling-light", "symfonisk-table-lamp"]),
        ("Govee ceiling light Wi-Fi help", ["govee-ceiling-light"]),
        ("Hue bridge light is blinking", ["hue-bridge"]),
        ("the bedroom lamp speaker is quiet", ["symfonisk-table-lamp"]),
        ("How do I reset the H60A1?", ["govee-ceiling-light"]),
        ("my thermostat shows E3", []),
        ("the speaker in the kitchen", ["sonos-roam", "sonos-roam-2"]),
    ],
)
def test_match(question, expected):
    assert ids(HOME.match(question)) == expected


def test_match_is_whole_word():
    assert HOME.match("my lightbulb flickers") == []


def test_real_registry_has_the_inventory():
    assert len(HOME) == 5 and "light" in HOME.types()


def write(tmp_path, text):
    path = tmp_path / "home.yaml"
    path.write_text(text)
    return path


def test_every_problem_is_reported_at_once(tmp_path):
    path = write(
        tmp_path,
        """devices:
  - {id: a, name: A, type: t, manufacturer: m, model: x,
     sources: [{type: pdf, location: missing.pdf, added: 2026-12-01},
               {type: fax, location: f, added: 2026-12-01}]}
  - {id: a, name: A2, type: t, manufacturer: m, model: y}
  - {id: b, name: B, type: t, manufacturer: m, model: z, colour: red}
""",
    )
    with pytest.raises(RegistryError) as err:
        load_registry(path)
    message = str(err.value)
    for problem in [
        "missing file missing.pdf",
        "unknown source type 'fax'",
        "a: duplicate device id",
        "b: ",
    ]:
        assert problem in message


def test_unknown_device_lists_known_ids():
    with pytest.raises(RegistryError, match="known: govee-ceiling-light"):
        HOME.get("thermostat")


def test_add_source_and_save_round_trip(tmp_path):
    reg = Registry(list(load_registry(check_files=False)), tmp_path / "out.yaml")
    src = Source(type="web", location="https://example.com/guide", added="2026-12-02")
    assert reg.add_source("symfonisk-table-lamp", src) is True
    assert reg.add_source("symfonisk-table-lamp", src) is False
    reg.save()
    again = load_registry(tmp_path / "out.yaml", check_files=False)
    assert (
        again.get("symfonisk-table-lamp").sources[0].location
        == "https://example.com/guide"
    )
    assert again.get("sonos-roam-2").sources[0].vision is True
    assert (
        "Lance to confirm" in again.get("govee-ceiling-light").notes
    )  # provenance survives saves
