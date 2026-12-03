"""Web-page extractor: fetch, keep a snapshot, main content to Markdown sections.

Each heading section becomes one PageRecord (page_number = section order,
origin = url#slug). source_id hashes the URL only, so re-adding a page whose
HTML changed replaces its old chunks.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from pathlib import Path

import httpx

with warnings.catch_warnings():
    # urllib3 (under trafilatura) warns about an optional SOCKS extra on import
    warnings.filterwarnings("ignore", message="SOCKS support in urllib3")
    import trafilatura

from hma.records import PageRecord, sha256_hex

USER_AGENT = "Mozilla/5.0 (compatible; home-manuals-agent/0.1)"


def fetch(url: str) -> str | bytes:
    """The page's HTML as text, or the raw bytes when the URL serves a PDF."""
    try:
        response = httpx.get(
            url, follow_redirects=True, timeout=60, headers={"User-Agent": USER_AGENT}
        )
        response.raise_for_status()
    except httpx.HTTPError as err:
        raise ValueError(f"could not fetch {url}: {err}") from err
    if response.content.startswith(b"%PDF"):
        return response.content
    return response.text


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "section"


def split_sections(markdown: str) -> list[tuple[str, str]]:
    """[(title, text)] split on Markdown headings; text before the first is "Overview"."""
    sections, title, lines = [], "Overview", []
    for line in markdown.splitlines():
        heading = re.match(r"^#{1,6}\s+(.*)", line)
        if heading:
            if "\n".join(lines).strip():
                sections.append((title, "\n".join(lines).strip()))
            title, lines = heading.group(1).strip(), [line]
        else:
            lines.append(line)
    if "\n".join(lines).strip():
        sections.append((title, "\n".join(lines).strip()))
    return sections


def extract_web(
    url: str,
    device_id: str,
    *,
    snapshot_dir: Path = Path("data/snapshots"),
    fetcher: Callable[[str], str | bytes] = fetch,
) -> list[PageRecord]:
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"not a web URL: {url}")
    html = fetcher(url)
    if isinstance(html, bytes):
        # a wrong source, not a programming error: reported like any bad input
        raise ValueError(f"{url} is a PDF, not a web page")  # noqa: TRY004
    source_id = sha256_hex(url)[:16]
    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    (snapshot_dir / f"{source_id}.html").write_text(html)

    markdown = trafilatura.extract(
        html, url=url, output_format="markdown", include_tables=True, favor_recall=True
    )
    if not markdown or not markdown.strip():
        raise ValueError(f"no main content found at {url}")
    seen: dict[str, int] = {}
    records = []
    for number, (title, text) in enumerate(split_sections(markdown), start=1):
        anchor = slug(title)
        seen[anchor] = seen.get(anchor, 0) + 1
        if seen[anchor] > 1:
            anchor = f"{anchor}-{seen[anchor]}"
        records.append(
            PageRecord(
                source_id=source_id,
                device_id=device_id,
                source_type="web",
                origin=f"{url}#{anchor}",
                page_number=number,
                text=text,
                content_hash=sha256_hex(text),
                image_path=str(snapshot_dir / f"{source_id}.html"),
            )
        )
    return records
