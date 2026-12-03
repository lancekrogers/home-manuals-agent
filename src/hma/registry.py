"""Device registry: registry/home.yaml, the devices in this home and where
their manuals come from. Paths in it are relative to the project directory."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path

import yaml

from hma.records import sha256_hex

DEFAULT_PATH = Path("registry/home.yaml")
HEADER = "# Device registry: the devices in this home and their manual sources.\n"
SOURCE_TYPES = {"pdf", "web", "photo"}
DEVICE_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


class RegistryError(ValueError):
    pass


@dataclass
class Source:
    type: str  # pdf | web | photo
    location: str  # path, URL, or comma-separated photo paths
    added: str
    pages: str | None = None  # "3-7"; PDF only
    vision: bool = False  # transcribe page images even when a text layer exists
    url: str | None = None  # where a PDF was downloaded from
    # pdf, photo: sha256 of the file bytes. web: sha256 of the extracted text,
    # which is how `hma refresh` sees that a page changed.
    sha256: str | None = None

    @property
    def local_only(self) -> bool:
        """A file with no URL to fetch it from again: it exists only on this machine."""
        return self.type != "web" and not self.url

    @property
    def source_id(self) -> str | None:
        """The id its chunks carry in the index, when it can be known from here."""
        if self.type == "web":
            return sha256_hex(self.location)[:16]
        return self.sha256[:16] if self.sha256 else None


@dataclass
class Device:
    id: str
    name: str
    type: str
    manufacturer: str
    model: str
    aliases: list[str] = field(default_factory=list)
    room: str | None = None
    notes: str | None = None  # provenance, e.g. "model assumed, not confirmed"
    sources: list[Source] = field(default_factory=list)

    def terms(self) -> list[str]:
        """Lowercased names this device answers to."""
        words = [self.id.replace("-", " "), self.name, self.model, *self.aliases]
        return sorted({w.lower() for w in words if w}, key=len, reverse=True)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _contains(text: str, term: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text) is not None


class Registry:
    def __init__(self, devices: list[Device], path: Path | None = None):
        self.devices = {d.id: d for d in devices}
        self.path = path

    def __iter__(self):
        return iter(self.devices.values())

    def __len__(self):
        return len(self.devices)

    def __contains__(self, device_id) -> bool:
        return device_id in self.devices

    def get(self, device_id: str) -> Device:
        try:
            return self.devices[device_id]
        except KeyError:
            known = ", ".join(sorted(self.devices)) or "none"
            raise RegistryError(
                f"unknown device {device_id!r} (known: {known})"
            ) from None

    def match(self, text: str) -> list[Device]:
        """Devices named in `text`.

        Whole-word, case-insensitive match on id, name, model and aliases, using
        each device's longest matching term. Two refinements:
        - A term shared by several devices ("light", "roam", "speaker") only
          counts when no device matched a term of its own. So "Hue bridge light"
          picks the bridge, while "the light" matches every light.
        - A term inside a longer matched term is dropped, so "Roam 2" never
          also matches the Roam.

        When no device was named by a term of its own and the text names a
        room a device is registered in, the room narrows the answer: see
        `_narrow_by_room`.
        """
        text = text.lower()
        named, by_own_term = self._named(text)
        return named if by_own_term else self._narrow_by_room(text, named)

    def names_one(self, text: str) -> bool:
        """True when `text` uses a name only one device answers to ("H60A1"),
        not just a word several share ("the light")."""
        return self._named(text.lower())[1]

    def _named(self, text: str) -> tuple[list[Device], bool]:
        """Devices matched by their terms, and whether a term only one device
        answers to did the matching."""
        hits = {}
        for device in self:
            found = [t for t in device.terms() if _contains(text, t)]
            if found:
                hits[device.id] = found[0]  # longest matching term
        shared = self._shared_terms()
        by_own_term = any(term not in shared for term in hits.values())
        if by_own_term:
            hits = {d: t for d, t in hits.items() if t not in shared}
        terms = list(hits.values())
        named = [
            self.devices[device_id]
            for device_id, term in hits.items()
            if not any(term != other and _contains(other, term) for other in terms)
        ]
        return named, by_own_term

    def _narrow_by_room(self, text: str, named: list[Device]) -> list[Device]:
        """Use a registered room named in `text` ("the speaker in the main bedroom").

        - A device registered in that room wins when the text names it or a
          word of its type ("speaker" for a "speaker lamp"), even over devices
          whose room is not recorded and so could be there.
        - If nothing in the room fits, devices registered in a different room
          drop out; ones with no room recorded stay.
        Only rooms some device is registered in are recognised: "the garage"
        changes nothing until a device is registered there.
        """
        rooms = {
            d.room.lower() for d in self if d.room and _contains(text, d.room.lower())
        }
        if not rooms:
            return named
        in_room = [
            d
            for d in self
            if d.room
            and d.room.lower() in rooms
            and (d in named or any(_contains(text, w) for w in _words(d.type)))
        ]
        return in_room or [d for d in named if not d.room]

    def _shared_terms(self) -> set[str]:
        seen, shared = set(), set()
        for device in self:
            for term in device.terms():
                (shared if term in seen else seen).add(term)
        return shared

    def types(self) -> list[str]:
        return sorted({d.type for d in self})

    def add_source(self, device_id: str, source: Source) -> bool:
        """Record a source on a device; False if it was already there. A source
        that is already there is updated in place and keeps its `added` date."""
        device = self.get(device_id)
        for n, existing in enumerate(device.sources):
            if existing.location == source.location:
                device.sources[n] = replace(source, added=existing.added)
                return False
        device.sources.append(source)
        return True

    def remove_source(self, device_id: str, location: str) -> Source:
        device = self.get(device_id)
        for source in device.sources:
            if source.location == location:
                device.sources.remove(source)
                return source
        have = ", ".join(s.location for s in device.sources) or "none"
        raise RegistryError(f"{device_id} has no source {location!r} (it has: {have})")

    def add_device(self, device: Device, *, allow_shared: bool = False) -> None:
        """Add a device, refusing names that would change how others match.

        A term (id, name, model or alias) that only one device answers to
        today picks that device outright. Giving the same term to a second
        device turns every question that uses it into "which one do you
        mean?", so that needs `allow_shared`.
        """
        problems = []
        if not DEVICE_ID.fullmatch(device.id):
            problems.append(
                f"id {device.id!r} must be lowercase letters, digits and hyphens"
            )
        if device.id in self.devices:
            problems.append(f"device {device.id!r} already exists")
        shared = self._shared_terms()
        for other in self:
            for term in device.terms():
                if term in other.terms() and term not in shared and not allow_shared:
                    problems.append(
                        f"{term!r} already means {other.id}; sharing it makes questions "
                        f"that say only {term!r} ask which device (--allow-shared to accept)"
                    )
        if problems:
            raise RegistryError("can't add device: " + "; ".join(problems))
        self.devices[device.id] = device

    def save(self, path: Path | None = None) -> None:
        path = Path(path or self.path or DEFAULT_PATH)
        data = {"devices": [_clean(asdict(d)) for d in self]}
        path.write_text(
            HEADER + yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        )


def _clean(device: dict) -> dict:
    device["sources"] = [
        {k: v for k, v in s.items() if v not in (None, False)}
        for s in device["sources"]
    ]
    return device


def load_registry(path: Path = DEFAULT_PATH, *, check_files: bool = True) -> Registry:
    """Load and validate. Every problem is reported at once."""
    path = Path(path)
    if not path.is_file():
        raise RegistryError(f"registry not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    devices, problems, seen = [], [], set()
    for n, entry in enumerate(raw.get("devices") or [], start=1):
        label = entry.get("id") or f"entry {n}"
        try:
            sources = [
                Source(**{**s, "added": str(s.get("added", date.today()))})
                for s in entry.get("sources") or []
            ]
            device = Device(**{**entry, "sources": sources})
        except TypeError as err:
            problems.append(f"{label}: {err}")
            continue
        if device.id in seen:
            problems.append(f"{device.id}: duplicate device id")
        seen.add(device.id)
        for s in device.sources:
            if s.type not in SOURCE_TYPES:
                problems.append(f"{device.id}: unknown source type {s.type!r}")
            elif check_files and s.type == "pdf" and not Path(s.location).is_file():
                problems.append(f"{device.id}: missing file {s.location}")
        devices.append(device)
    if problems:
        raise RegistryError("registry problems:\n  " + "\n  ".join(problems))
    return Registry(devices, path)
