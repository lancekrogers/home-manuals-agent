"""Looking after the registry and the manuals folder: what `hma devices`,
`remove-source`, `fetch-manuals` and `refresh` do. Each function takes the
registry, index and fetcher it works on, so tests pass fakes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hma.records import sha256_hex
from hma.registry import Device, Registry, Source


def source_files(source: Source) -> list[Path]:
    """The local files a pdf or photo source needs (none for a web page)."""
    if source.type == "web":
        return []
    if source.type == "pdf":
        return [Path(source.location)]
    location = Path(source.location)
    if "," not in source.location:
        return [location]  # a photo folder
    return [Path(p.strip()) for p in source.location.split(",") if p.strip()]


def source_status(device: Device, source: Source, counts: dict) -> str:
    """One phrase on whether this source can answer questions, and if not, why."""
    missing = [str(p) for p in source_files(source) if not p.exists()]
    chunks = counts.get((device.id, source.source_id), 0) if source.source_id else None
    if chunks:
        return f"{chunks} chunks indexed"
    if missing and source.local_only:
        return "file missing, and it has no URL: copy it back, then add-source"
    if missing:
        return "file missing: run just fetch-manuals"
    if chunks is None:
        return f"not checked: run just add-source {device.id} to record its hash"
    return f"not indexed: run just add-source {device.id}"


def devices_report(registry: Registry, counts: dict[tuple[str, str], int]) -> str:
    """What `hma devices` prints: every device, its sources and their state."""
    lines = []
    for device in registry:
        room = f", room: {device.room}" if device.room else ""
        lines.append(
            f"{device.id}  {device.name} ({device.manufacturer} {device.model}){room}"
        )
        indexed = sum(n for (d, _), n in counts.items() if d == device.id)
        if not device.sources:
            lines.append("  no manual registered: questions about it are refused")
        for source in device.sources:
            pages = f" pages {source.pages}" if source.pages else ""
            where = " (local only)" if source.local_only else ""
            lines.append(
                f"  {source.type:5} {source.location}{pages}{where}\n"
                f"        added {source.added}; "
                f"{source_status(device, source, counts)}"
            )
        if device.sources and not indexed:
            lines.append("  nothing indexed for this device yet")
    return "\n".join(lines)


def remove_source(registry: Registry, index, device_id: str, location: str) -> int:
    """Drop a source from the registry and its chunks from the index. Files
    under manuals/ are left where they are. Returns the chunks removed."""
    source = registry.remove_source(device_id, location)
    removed = index.delete_source(source.source_id) if source.source_id else 0
    registry.save()
    return removed


@dataclass(frozen=True)
class Fetched:
    device_id: str
    location: str
    status: str  # present | downloaded | changed | missing | failed
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("present", "downloaded")


def fetch_manuals(
    registry: Registry, fetcher: Callable[[str], str | bytes]
) -> list[Fetched]:
    """Put back every manual file the registry lists and this folder lacks.

    A PDF with a URL is downloaded and must match its recorded sha256. A file
    with no URL can't be rebuilt, so it is reported as missing with the
    reason. A file that is present but differs from its hash is reported and
    left alone.
    """
    results = []
    for device in registry:
        for source in device.sources:
            if source.type == "web":
                continue
            done = _fetch_one(device.id, source, fetcher)
            results.append(done)
    return results


def _fetch_one(device_id: str, source: Source, fetcher) -> Fetched:
    files = source_files(source)
    missing = [p for p in files if not p.exists()]
    if not missing:
        if source.type == "pdf" and source.sha256:
            actual = sha256_hex(files[0].read_bytes())
            if actual != source.sha256:
                return Fetched(
                    device_id,
                    source.location,
                    "changed",
                    f"sha256 is {actual[:12]}…, the registry has {source.sha256[:12]}…",
                )
        return Fetched(device_id, source.location, "present")
    if source.local_only:
        return Fetched(
            device_id,
            source.location,
            "missing",
            "no URL to fetch it from: copy the file back by hand",
        )
    try:
        body = fetcher(source.url)
    except ValueError as err:
        return Fetched(device_id, source.location, "failed", str(err))
    if not isinstance(body, bytes) or not body.startswith(b"%PDF"):
        return Fetched(
            device_id, source.location, "failed", f"{source.url} no longer serves a PDF"
        )
    actual = sha256_hex(body)
    if source.sha256 and actual != source.sha256:
        return Fetched(
            device_id,
            source.location,
            "failed",
            f"downloaded file has sha256 {actual[:12]}…, expected "
            f"{source.sha256[:12]}…: the manufacturer changed it. Not saved; "
            f"take the new one with: just add-source {device_id} {source.url}",
        )
    target = Path(source.location)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    return Fetched(device_id, source.location, "downloaded", source.url)


def upstream_pdf_changed(source: Source, fetcher) -> bool | None:
    """Has the PDF at the source's URL changed? None when it can't be told."""
    if source.type != "pdf" or not source.url or not source.sha256:
        return None
    body = fetcher(source.url)
    if not isinstance(body, bytes):
        return None
    return sha256_hex(body) != source.sha256
