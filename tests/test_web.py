import pytest

from hma.extract.web import extract_web, split_sections

HTML = """<html><head><title>Roam guide</title></head><body>
<nav>Shop Support Sign in</nav>
<article>
<h1>Sonos Roam</h1>
<p>Enjoy up to 10 hours of continuous playback on a single charge. The battery light
blinks orange when the battery is low and is solid orange while charging.</p>
<h2>Status light</h2>
<p>Blinking blue means Bluetooth pairing mode. Solid blue means connected to a device
using Bluetooth. Flashing orange means the product is too hot.</p>
<h2>Status light</h2>
<p>Solid white means the speaker is on and working normally, so nothing needs fixing.</p>
</article>
<footer>Copyright Sonos</footer>
</body></html>"""

URL = "https://www.example.com/guides/roam"


def test_sections_become_records(tmp_path):
    records = extract_web(URL, "roam", snapshot_dir=tmp_path, fetcher=lambda u: HTML)
    texts = " ".join(r.text for r in records)
    assert "Blinking blue means Bluetooth pairing mode" in texts
    assert "Shop Support Sign in" not in texts  # boilerplate dropped
    assert [r.page_number for r in records] == list(range(1, len(records) + 1))
    assert all(r.source_type == "web" and r.device_id == "roam" for r in records)
    origins = [r.origin for r in records]
    assert f"{URL}#status-light" in origins and f"{URL}#status-light-2" in origins


def test_snapshot_saved_and_source_id_stable_across_html_changes(tmp_path):
    first = extract_web(URL, "roam", snapshot_dir=tmp_path, fetcher=lambda u: HTML)
    changed = HTML.replace("10 hours", "11 hours")
    second = extract_web(URL, "roam", snapshot_dir=tmp_path, fetcher=lambda u: changed)
    assert first[0].source_id == second[0].source_id
    assert first[0].content_hash != second[0].content_hash
    assert (tmp_path / f"{first[0].source_id}.html").read_text() == changed


def test_page_without_main_content_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no main content"):
        extract_web(
            URL, "roam", snapshot_dir=tmp_path, fetcher=lambda u: "<html></html>"
        )


def test_non_url_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="not a web URL"):
        extract_web("manuals/x.pdf", "roam", snapshot_dir=tmp_path)


def test_fetch_failure_is_a_value_error(tmp_path):
    def broken(url):
        raise ValueError(f"could not fetch {url}: 404")

    with pytest.raises(ValueError, match="could not fetch"):
        extract_web(URL, "roam", snapshot_dir=tmp_path, fetcher=broken)


def test_split_sections():
    md = "intro text\n# A\nalpha\n## B\nbeta"
    assert [t for t, _ in split_sections(md)] == ["Overview", "A", "B"]
