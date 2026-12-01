"""PDF extractor: text layer per page, page images, vision fallback.

Pages whose text layer is (nearly) empty, such as scanned pages or manuals
whose text is drawn as outlines like the Govee H60A1, are transcribed from the
rendered page image by `transcribe`. `vision=True` transcribes every page even
when a text layer exists, for PDFs whose text layer is incomplete (the Sonos
Roam 2 quick start keeps its labels but drops its setup steps; D008). Transcriptions are cached next to the
image, per model, so re-ingesting does not call the model again.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pypdfium2 as pdfium

from hma.records import PageRecord, page_numbers, sha256_hex

MIN_TEXT_CHARS = 20  # below this a page counts as image-only
RENDER_SCALE = 2.0  # 144 dpi; enough for small manual print


def extract_pdf(
    path: str | Path,
    device_id: str,
    *,
    pages: str | None = None,
    vision: bool = False,
    image_dir: Path = Path("data/pages"),
    transcribe: Callable[[Path], str] | None = None,
) -> list[PageRecord]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"manual not found: {path}")
    data = path.read_bytes()
    if not data.startswith(b"%PDF"):
        raise ValueError(f"not a PDF: {path}")

    source_id = sha256_hex(data)[:16]
    doc = pdfium.PdfDocument(data)
    out_dir = Path(image_dir) / source_id
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for number in page_numbers(pages, len(doc)):
        page = doc[number - 1]
        image_path = out_dir / f"p{number}.png"
        if not image_path.exists():
            page.render(scale=RENDER_SCALE).to_pil().save(image_path)
        text = page.get_textpage().get_text_range().strip()
        if (vision or len(text) < MIN_TEXT_CHARS) and transcribe is not None:
            text = _cached(image_path, transcribe)
        records.append(
            PageRecord(
                source_id=source_id,
                device_id=device_id,
                source_type="pdf",
                origin=f"{path.name}#p{number}",
                page_number=number,
                text=text,
                content_hash=sha256_hex(text),
                image_path=str(image_path),
            )
        )
    return records


def _cached(image_path: Path, transcribe: Callable[[Path], str]) -> str:
    tag = re.sub(r"[^A-Za-z0-9.-]+", "_", getattr(transcribe, "name", "custom"))
    cache = image_path.with_name(f"{image_path.stem}.{tag}.md")
    if cache.exists():
        return cache.read_text()
    text = transcribe(image_path)
    cache.write_text(text)
    return text
