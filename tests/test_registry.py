import pytest

from hma.registry import Device, Registry, RegistryError, Source, load_registry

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
        # rooms: a device known to be in the named room wins over ones that could be
        ("the speaker in the main bedroom", ["symfonisk-table-lamp"]),
        ("the light in the Main Bedroom flickers", ["symfonisk-table-lamp"]),
        # only rooms a device is registered in are recognised: "garage" changes nothing
        ("the speaker in the garage", ["sonos-roam", "sonos-roam-2"]),
        (
            "the light in the garage won't turn on",
            ["govee-ceiling-light", "symfonisk-table-lamp"],
        ),
        ("the blinds won't go down", ["graywind-blinds"]),
        # a device named outright is that device, whatever room is mentioned
        ("the SYMFONISK table lamp I moved to the office", ["symfonisk-table-lamp"]),
        ("my Roam 2 in the main bedroom won't charge", ["sonos-roam-2"]),
        # nothing in that room fits, and nothing else is named
        ("the thermostat in the main bedroom shows E3", []),
        ("How do I reset the garage door opener?", []),
    ],
)
def test_match(question, expected):
    assert ids(HOME.match(question)) == expected


def test_match_is_whole_word():
    assert HOME.match("my lightbulb flickers") == []


def test_real_registry_has_the_inventory():
    assert len(HOME) == 6 and "light" in HOME.types()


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
        "not confirmed" in again.get("govee-ceiling-light").notes
    )  # provenance survives saves


def thermostat(**changes):
    """A device the real registry doesn't have."""
    fields = {
        "id": "hall-thermostat",
        "name": "Nest Learning Thermostat",
        "type": "thermostat",
        "manufacturer": "Google",
        "model": "T3007ES",
        "aliases": ["thermostat", "nest"],
        "room": "Hallway",
    }
    return Device(**{**fields, **changes})


def home():
    return load_registry(check_files=False)


def test_add_device_round_trips_and_matches(tmp_path):
    reg = home()
    reg.add_device(thermostat())
    reg.save(tmp_path / "home.yaml")
    again = load_registry(tmp_path / "home.yaml", check_files=False)
    assert again.get("hall-thermostat").room == "Hallway"
    assert ids(again.match("the thermostat shows E3")) == ["hall-thermostat"]
    assert ids(again.match("the thing in the hallway clicks")) == []
    assert ids(again.match("the speaker in the hallway")) == [
        "sonos-roam",
        "sonos-roam-2",
    ]
    assert ids(again.match("How do I reset the H60A1?")) == ["govee-ceiling-light"]


@pytest.mark.parametrize(
    ("device", "reason"),
    [
        (thermostat(id="hue-bridge"), "device 'hue-bridge' already exists"),
        (thermostat(id="Hall Thermostat"), "lowercase letters, digits and hyphens"),
        (thermostat(aliases=["hue bridge"]), "'hue bridge' already means hue-bridge"),
        (thermostat(model="H60A1"), "'h60a1' already means govee-ceiling-light"),
    ],
)
def test_add_device_rejects_with_the_reason(device, reason):
    reg = home()
    with pytest.raises(RegistryError, match=reason):
        reg.add_device(device)
    assert "hall-thermostat" not in reg


def test_a_term_several_devices_already_share_can_be_reused():
    reg = home()
    reg.add_device(
        thermostat(aliases=["light"])
    )  # the Govee and the lamp share "light"
    assert "hall-thermostat" in reg


def test_allow_shared_accepts_a_colliding_name():
    reg = home()
    reg.add_device(thermostat(aliases=["hue"]), allow_shared=True)
    assert sorted(ids(reg.match("the hue is offline"))) == [
        "hall-thermostat",
        "hue-bridge",
    ]


def test_source_ids_and_local_only():
    pdf = Source("pdf", "manuals/x/a.pdf", "2026-12-03", sha256="ab" * 32)
    assert pdf.source_id == "ab" * 8 and pdf.local_only
    assert not Source(
        "pdf", "a.pdf", "2026-12-03", url="https://x.test/a.pdf"
    ).local_only
    web = Source("web", "https://x.test/guide", "2026-12-03", sha256="cd" * 32)
    assert web.source_id != "cd" * 8 and not web.local_only  # keyed by its URL
    assert Source("photo", "manuals/x/photos", "2026-12-03").source_id is None


def test_re_adding_a_source_updates_it_and_keeps_its_date(tmp_path):
    reg = Registry(list(home()), tmp_path / "out.yaml")
    first = Source("web", "https://x.test/guide", "2026-12-01", sha256="aa" * 32)
    later = Source("web", "https://x.test/guide", "2026-12-09", sha256="bb" * 32)
    assert reg.add_source("hue-bridge", first) is True
    assert reg.add_source("hue-bridge", later) is False
    kept = reg.get("hue-bridge").sources[-1]
    assert (kept.added, kept.sha256) == ("2026-12-01", "bb" * 32)


def test_remove_source_names_what_the_device_has():
    reg = home()
    with pytest.raises(RegistryError, match="it has: https://www.philips-hue.com"):
        reg.remove_source("hue-bridge", "manuals/nope.pdf")
    removed = reg.remove_source("hue-bridge", reg.get("hue-bridge").sources[0].location)
    assert removed.type == "web" and reg.get("hue-bridge").sources == []


def test_registered_pdfs_record_where_they_came_from():
    """fetch-manuals can rebuild a clone only from what the registry holds."""
    for device in home():
        for source in device.sources:
            if source.type == "pdf":
                assert source.sha256, f"{device.id}: {source.location} has no sha256"


def test_names_one_tells_a_device_own_name_from_a_shared_word():
    assert HOME.names_one("How do I reset the H60A1?")
    assert not HOME.names_one("the light won't turn on")
    assert not HOME.names_one("my thermostat shows E3")
