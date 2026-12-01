"""Device registry: registry/home.yaml (contracts.md "Registry")."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_PATH = Path("registry/home.yaml")


class RegistryError(ValueError):
    pass


@dataclass
class Source:
    type: str  # pdf | web | photo
    location: str  # path, URL, or comma-separated photo paths
    added: str
    pages: str | None = None


@dataclass
class Device:
    id: str
    name: str
    type: str
    manufacturer: str
    model: str
    aliases: list[str] = field(default_factory=list)
    room: str | None = None
    sources: list[Source] = field(default_factory=list)


def load_registry(path: Path = DEFAULT_PATH) -> dict[str, Device]:
    if not Path(path).is_file():
        raise RegistryError(f"registry not found: {path}")
    raw = yaml.safe_load(Path(path).read_text()) or {}
    devices: dict[str, Device] = {}
    for entry in raw.get("devices") or []:
        try:
            sources = [
                Source(**{**s, "added": str(s["added"])})
                for s in entry.get("sources") or []
            ]
            device = Device(**{**entry, "sources": sources})
        except (TypeError, KeyError) as err:
            raise RegistryError(
                f"bad registry entry {entry.get('id')!r}: {err}"
            ) from err
        if device.id in devices:
            raise RegistryError(f"duplicate device id {device.id!r}")
        devices[device.id] = device
    return devices


def get_device(devices: dict[str, Device], device_id: str) -> Device:
    try:
        return devices[device_id]
    except KeyError:
        known = ", ".join(sorted(devices)) or "none"
        raise RegistryError(f"unknown device {device_id!r} (known: {known})") from None
