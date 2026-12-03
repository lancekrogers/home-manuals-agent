"""Load evals/dataset.jsonl, the eval spec: one row per question with its
reference answer, expected outcome and citations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATASET = Path(__file__).with_name("dataset.jsonl")


def load_rows(
    split: str = "full", path: Path = DATASET, device: str | None = None
) -> list[dict]:
    """Rows for a split. "thin" is the thin-slice subset; "full" is every row.
    `device` keeps only the rows whose expected device is that one."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if split != "full":
        rows = [r for r in rows if r["metadata"]["split"] == split]
    if device:
        rows = [r for r in rows if r["outputs"].get("device_id") == device]
    return rows


def row_key(row: dict) -> str:
    """Stable id for a row: its question, so edits to answers update in place."""
    return hashlib.sha256(row["inputs"]["question"].encode()).hexdigest()[:12]
