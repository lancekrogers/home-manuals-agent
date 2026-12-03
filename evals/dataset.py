"""Load evals/dataset.jsonl, the eval spec: one row per question with its
reference answer, expected outcome and citations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATASET = Path(__file__).with_name("dataset.jsonl")


def load_rows(
    split: str = "full",
    path: Path = DATASET,
    device: str | None = None,
    category: str | None = None,
) -> list[dict]:
    """Rows for a split. "thin" is the thin-slice subset; "full" is every row.
    `device` keeps only the rows whose expected device is that one, `category`
    only the rows of that category ("follow-up", "diagram", ...)."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if split != "full":
        rows = [r for r in rows if r["metadata"]["split"] == split]
    if device:
        rows = [r for r in rows if r["outputs"].get("device_id") == device]
    if category:
        rows = [r for r in rows if r["metadata"]["category"] == category]
    return rows


def unavailable_devices(registry, indexed: set[str]) -> list[str]:
    """Devices whose rows can't be run here: nothing of theirs is indexed, and
    every manual they have exists only on the machine that added it (a file
    with no URL), so a clone has no way to get it.

    A device with no manual at all is not one of these: its rows expect a
    refusal. Nor is one whose manual can be fetched: that is a setup step
    left undone, and its rows should fail.
    """
    return [
        device.id
        for device in registry
        if device.sources
        and device.id not in indexed
        and all(source.local_only for source in device.sources)
    ]


def set_aside(rows: list[dict], devices: list[str]) -> tuple[list[dict], list[dict]]:
    """(rows to run, rows that expect one of `devices`)."""
    skipped = [r for r in rows if r["outputs"].get("device_id") in devices]
    return [r for r in rows if r not in skipped], skipped


def row_key(row: dict) -> str:
    """Stable id for a row: its question, so edits to answers update in place."""
    return hashlib.sha256(row["inputs"]["question"].encode()).hexdigest()[:12]
