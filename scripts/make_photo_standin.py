"""Recreate the Sonos Roam photo stand-in (D007): the original Roam quick start
page 1 rendered, rotated 2.5 degrees, darkened slightly and saved as JPEG q70,
to stand in for a phone photo of the paper insert until Lance takes real ones.

    uv run python scripts/make_photo_standin.py
"""

from pathlib import Path

import httpx
import pypdfium2 as pdfium
from PIL import ImageEnhance

URL = "https://sonos.com/pdfs/quickstart/roam.pdf"
OUT = Path("manuals/sonos-roam/photos/IMG_0001.jpg")


def main() -> None:
    pdf = httpx.get(URL, follow_redirects=True, timeout=30).raise_for_status().content
    page = pdfium.PdfDocument(pdf)[0].render(scale=1.8).to_pil().convert("RGB")
    photo = page.rotate(2.5, expand=True, fillcolor=(205, 200, 190))
    photo = ImageEnhance.Brightness(photo).enhance(0.92)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    photo.save(OUT, quality=70)
    print(f"wrote {OUT} {photo.size}")


if __name__ == "__main__":
    main()
