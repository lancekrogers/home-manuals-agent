"""Photo extractor: photos of a paper manual -> one PageRecord per photo.

Photos are ordered by file name (natural order: IMG_2 before IMG_10), rotated
upright from EXIF, saved as PNG under data/pages/<source_id>/, and transcribed
by the vision model (cached per photo and model, like scanned PDF pages).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from hma.extract.pdf import _cached
from hma.records import PageRecord, sha256_hex

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff"}


def _natural(path: Path):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


def photo_paths(location: str) -> list[Path]:
    """A directory of photos, or a comma-separated list of files."""
    if Path(location).is_dir():
        paths = [
            p for p in Path(location).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
        ]
    else:
        paths = [Path(p.strip()) for p in location.split(",") if p.strip()]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"photo not found: {', '.join(missing)}")
    if not paths:
        raise ValueError(f"no photos in {location}")
    return sorted(paths, key=_natural)


def extract_photos(
    location: str,
    device_id: str,
    *,
    image_dir: Path = Path("data/pages"),
    transcribe: Callable[[Path], str],
) -> list[PageRecord]:
    paths = photo_paths(location)
    source_id = sha256_hex(b"".join(p.read_bytes() for p in paths))[:16]
    out_dir = Path(image_dir) / source_id
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for number, path in enumerate(paths, start=1):
        image_path = out_dir / f"p{number}.png"
        if not image_path.exists():
            try:
                with Image.open(path) as img:
                    ImageOps.exif_transpose(img).convert("RGB").save(image_path)
            except (UnidentifiedImageError, OSError) as err:
                raise ValueError(f"unreadable photo {path}: {err}") from err
        text = _cached(image_path, transcribe)
        records.append(
            PageRecord(
                source_id=source_id,
                device_id=device_id,
                source_type="photo",
                origin=path.name,
                page_number=number,
                text=text,
                content_hash=sha256_hex(text),
                image_path=str(image_path),
            )
        )
    return records
