"""PageRecord: what every extractor (PDF, web, photo) produces."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

SourceType = Literal["pdf", "web", "photo"]


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class PageRecord:
    source_id: (
        str  # sha256 of the source bytes (or URL + fetched HTML), first 16 hex chars
    )
    device_id: str
    source_type: SourceType
    origin: str  # "H60A1.pdf#p6", "https://...#section", "IMG_0042.jpg"
    page_number: int  # 1-based
    text: str
    content_hash: str  # sha256 of text, for deduplication
    image_path: str | None = None
    has_diagram: bool = False
    diagram_description: str | None = None
    transcribed: bool = False  # text read off the page image by the vision model


def page_numbers(spec: str | None, page_count: int) -> list[int]:
    """Parse "3-7,30" into [3, 4, 5, 6, 7, 30]; None means every page."""
    if not spec:
        return list(range(1, page_count + 1))
    numbers: list[int] = []
    for part in str(spec).split(","):
        start, _, end = part.strip().partition("-")
        first, last = int(start), int(end or start)
        if not 1 <= first <= last <= page_count:
            raise ValueError(f"page range {part!r} outside 1-{page_count}")
        numbers.extend(range(first, last + 1))
    return numbers
