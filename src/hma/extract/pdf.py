"""PDF extractor: text layer per page, page images, vision fallback.

A page is transcribed from its rendered image by `transcribe` when its text
layer can't be used:

- there is (nearly) none: scanned pages, or text drawn as outlines like the
  Govee H60A1;
- the source sets `vision: true`, for a text layer that is incomplete in a way
  no check can see (the Sonos Roam 2 quick start keeps its labels but drops
  its setup steps);
- the text layer is there but wrong (`text_layer_problem`). Length alone
  doesn't show that: the Graywind blinds guide has text on 45 of 46 pages,
  with every "f" replaced by an unmapped character, button icons missing and
  whole passages shifted by one letter.

Transcriptions are cached next to the image, per model, so re-ingesting does
not call the model again.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pypdfium2 as pdfium

from hma.records import PageRecord, page_numbers, sha256_hex

MIN_TEXT_CHARS = 20  # below this a page counts as image-only
RENDER_SCALE = 2.0  # 144 dpi; enough for small manual print

# Private-use and replacement characters: the PDF's font has glyphs with no
# Unicode mapping, so letters and symbols come out as placeholders.
_UNMAPPED = re.compile("[\ue000-\uf8ff\ufffd]")
_QUOTED = re.compile(r'"([^"\n]*)"|“([^”\n]*)”')
_COMMON_WORDS = frozenset(
    [
        "the",
        "and",
        "to",
        "of",
        "a",
        "in",
        "is",
        "for",
        "on",
        "with",
        "your",
        "you",
        "it",
        "this",
        "that",
        "be",
        "or",
        "as",
        "at",
        "by",
        "an",
        "are",
        "from",
        "not",
        "can",
        "will",
        "if",
        "when",
        "then",
        "press",
        "hold",
        "until",
        "after",
        "before",
        "into",
        "up",
        "down",
        "off",
        "all",
        "no",
        "do",
        "have",
        "has",
        "one",
        "two",
        "each",
        "use",
        "set",
        "any",
        "out",
        "make",
        "sure",
    ]
)
MIN_WORDS_TO_JUDGE = 40
MIN_COMMON_SHARE = 0.05


def text_layer_problem(text: str) -> str | None:
    """Why this page's text layer can't be trusted, or None if it looks fine.

    The common-word check is English-only: a page in another language is sent
    to the vision model too. That costs a transcription and loses nothing.
    """
    if _UNMAPPED.search(text):
        return "unmapped characters"
    if any(not (a or b).strip() for a, b in _QUOTED.findall(text)):
        return "empty quotes where a symbol was printed"
    words = re.findall(r"[A-Za-z]+", text)
    if len(words) >= MIN_WORDS_TO_JUDGE:
        common = sum(w.lower() in _COMMON_WORDS for w in words)
        if common / len(words) < MIN_COMMON_SHARE:
            return "no recognisable words"
    return None


def pages_to_transcribe(texts: dict[int, str], vision: bool = False) -> dict[int, str]:
    """{page number: reason} for the pages whose text must come from the image.

    Unmapped characters mean the font's mapping is broken, and that font is
    used on the other pages too, where the damage may not show (a page with no
    "f" on it looks clean). So one such page sends the whole document.
    """
    if vision:
        return dict.fromkeys(texts, "the source sets vision")
    reasons = {}
    for number, text in texts.items():
        if len(text) < MIN_TEXT_CHARS:
            reasons[number] = "no text layer"
        elif problem := text_layer_problem(text):
            reasons[number] = problem
    broken = next((n for n, r in reasons.items() if r == "unmapped characters"), None)
    if broken is not None:
        for number in texts:
            reasons.setdefault(number, f"unmapped characters on page {broken}")
    return reasons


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

    texts = {}
    for number in page_numbers(pages, len(doc)):
        page = doc[number - 1]
        image_path = out_dir / f"p{number}.png"
        if not image_path.exists():
            page.render(scale=RENDER_SCALE).to_pil().save(image_path)
        texts[number] = page.get_textpage().get_text_range().strip()
    from_image = pages_to_transcribe(texts, vision) if transcribe is not None else {}

    records = []
    for number, text in texts.items():
        image_path = out_dir / f"p{number}.png"
        if number in from_image:
            text = cached_transcription(image_path, transcribe)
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
                transcribed=number in from_image,
            )
        )
    return records


def cached_transcription(image_path: Path, transcribe: Callable[[Path], str]) -> str:
    tag = re.sub(r"[^A-Za-z0-9.-]+", "_", getattr(transcribe, "name", "custom"))
    cache = image_path.with_name(f"{image_path.stem}.{tag}.md")
    if cache.exists():
        return cache.read_text()
    text = transcribe(image_path)
    cache.write_text(text)
    return text
