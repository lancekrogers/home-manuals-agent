"""add_source: extract a device's manual and (re)index it.

The thin slice handles PDFs. 004_01 wraps these steps in the add_source graph
(route -> extract -> index), and 005 adds the web and photo routes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hma.extract.pdf import extract_pdf
from hma.index import ManualIndex
from hma.records import PageRecord


@dataclass
class IngestResult:
    source_id: str
    pages: int
    chunks: int
    replaced: int  # chunks removed from an earlier ingest of the same source


def add_pdf_source(
    index: ManualIndex,
    device_id: str,
    path: str | Path,
    *,
    pages: str | None,
    image_dir: Path,
    transcribe,
    vision: bool = False,
) -> tuple[IngestResult, list[PageRecord]]:
    records = extract_pdf(
        path,
        device_id,
        pages=pages,
        vision=vision,
        image_dir=image_dir,
        transcribe=transcribe,
    )
    if not records:
        raise ValueError(f"no pages extracted from {path}")
    source_id = records[0].source_id
    replaced = index.delete_source(source_id)
    chunks = index.add_records(records)
    return IngestResult(source_id, len(records), chunks, replaced), records
