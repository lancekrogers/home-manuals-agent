"""Extraction-quality eval: does each extractor recover the page text?

    uv run python -m evals.extraction_quality        # table over evals/extraction/cases.yaml

Score = line recall: the share of ground-truth lines found in the extracted
text. Matching is on tokens, so "RGBWWW" does not count as "RGBWW". A line
counts when its longest contiguous token run in the text covers at least 90%
of the line. Runs offline: vision pages come from the transcription cache,
web pages from the saved snapshot. A cache miss is reported, not filled.

A PDF case with `vision: true`, or with `compare_text_layer: true` when the
extractor decides by itself to transcribe the page, gets a second row scored
on the raw text layer, so the table shows what transcription bought.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

import yaml

CASES = Path(__file__).with_name("extraction") / "cases.yaml"
THRESHOLD = 0.9


def tokens(text: str) -> list[str]:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[*#|`>_]", " ", text)
    return re.findall(r"[a-z0-9@°+'.:/()-]+", text)


def _strip(tok: str) -> str:
    return tok.strip(".:,'\"()")


def line_found(line: str, text_tokens: list[str]) -> bool:
    want = [_strip(t) for t in tokens(line) if _strip(t)]
    have = [_strip(t) for t in text_tokens if _strip(t)]
    if not want:
        return True
    match = SequenceMatcher(None, want, have, autojunk=False).find_longest_match(
        0, len(want), 0, len(have)
    )
    return match.size / len(want) >= THRESHOLD


def score(extracted: str, lines: list[str]) -> dict:
    have = tokens(extracted)
    missed = [line for line in lines if not line_found(line, have)]
    return {
        "key": "extraction_line_recall",
        "score": 1 - len(missed) / len(lines),
        "missed": missed,
    }


class CacheOnly:
    """A transcriber that only reads cached transcriptions (no model calls)."""

    def __init__(self, name: str):
        self.name = name

    def __call__(self, image_path: Path) -> str:
        raise LookupError(f"no cached transcription for {image_path} ({self.name})")


def extracted_text(case: dict, *, vision_model: str, data_dir: Path, mode: str) -> str:
    from hma.extract.pdf import extract_pdf
    from hma.extract.photo import extract_photos
    from hma.extract.web import extract_web
    from hma.records import sha256_hex

    pages = data_dir / "pages"
    if case["type"] == "web":
        snapshot = data_dir / "snapshots" / f"{sha256_hex(case['location'])[:16]}.html"
        records = extract_web(
            case["location"],
            case["device"],
            snapshot_dir=data_dir / "snapshots",
            fetcher=lambda url: snapshot.read_text(),
        )
        return "\n".join(r.text for r in records)
    if case["type"] == "photo":
        records = extract_photos(
            case["location"],
            case["device"],
            image_dir=pages,
            transcribe=CacheOnly(vision_model),
        )
    else:
        text_layer_only = mode == "text_layer"  # the comparison row: no vision at all
        records = extract_pdf(
            case["location"],
            case["device"],
            pages=str(case["page"]),
            vision=case.get("vision", False) and not text_layer_only,
            image_dir=pages,
            transcribe=None if text_layer_only else CacheOnly(vision_model),
        )
    return "\n".join(r.text for r in records if r.page_number == case.get("page", 1))


def load_cases() -> list[dict]:
    return yaml.safe_load(CASES.read_text())["cases"]


def report(vision_model: str, data_dir: Path) -> list[dict]:
    rows = []
    for case in load_cases():
        if case.get("vision"):
            modes = ["vision", "text_layer"]
        elif case.get("compare_text_layer"):
            modes = ["default", "text_layer"]
        else:
            modes = ["default"]
        for mode in modes:
            try:
                text = extracted_text(
                    case, vision_model=vision_model, data_dir=data_dir, mode=mode
                )
                result = score(text, case["lines"])
            except (LookupError, FileNotFoundError) as err:
                result = {"score": None, "missed": [], "error": str(err)}
            rows.append(
                {"case": case["id"], "type": case["type"], "mode": mode, **result}
            )
    return rows


def main() -> int:
    from hma.app import settings

    s = settings()
    rows = report(s.vision_model, s.data_dir)
    print(f"vision model: {s.vision_model}\n")
    print(f"{'case':16} {'type':6} {'mode':11} recall  missed")
    for r in rows:
        shown = "n/a" if r["score"] is None else f"{r['score']:.2f}"
        print(
            f"{r['case']:16} {r['type']:6} {r['mode']:11} {shown:6}  {len(r['missed'])}"
        )
        for line in r["missed"]:
            print(f"{'':37}- {line}")
        if r.get("error"):
            print(f"{'':37}! {r['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
