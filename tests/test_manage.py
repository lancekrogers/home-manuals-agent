"""Registry and manuals-folder upkeep with fakes: no network, no models."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from hma.index import ManualIndex
from hma.manage import (
    devices_report,
    fetch_manuals,
    remove_source,
    upstream_pdf_changed,
)
from hma.records import PageRecord, sha256_hex
from hma.registry import Device, Registry, RegistryError, Source
from tests.pdf_fixture import make_pdf

PDF = make_pdf(["Hold the button for 6 seconds."])
URL = "https://x.test/guide.pdf"


def device(device_id="blinds", sources=()):
    return Device(
        device_id, "Smart blinds", "blinds", "Graywind", "58509", sources=list(sources)
    )


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # source locations are project-relative
    return tmp_path


def pdf_source(location="manuals/blinds/guide.pdf", url=URL, data=PDF):
    return Source("pdf", location, "2026-12-03", url=url, sha256=sha256_hex(data))


def record(source: Source, device_id="blinds"):
    return PageRecord(
        source_id=source.source_id,
        device_id=device_id,
        source_type=source.type,
        origin="guide.pdf#p1",
        page_number=1,
        text="Hold the button for 6 seconds.",
        content_hash="h",
    )


def test_missing_pdf_with_a_url_is_downloaded_and_verified(home):
    reg = Registry([device(sources=[pdf_source()])])
    (result,) = fetch_manuals(reg, lambda url: PDF)
    assert result.status == "downloaded" and result.ok
    assert (home / "manuals/blinds/guide.pdf").read_bytes() == PDF
    (again,) = fetch_manuals(reg, lambda url: 1 / 0)  # present: nothing is fetched
    assert again.status == "present"


def test_download_that_does_not_match_its_hash_is_not_saved(home):
    reg = Registry([device(sources=[pdf_source()])])
    (result,) = fetch_manuals(reg, lambda url: make_pdf(["A newer edition."]))
    assert result.status == "failed" and "expected" in result.detail
    assert "just add-source blinds" in result.detail
    assert not (home / "manuals/blinds/guide.pdf").exists()


def test_local_only_file_is_reported_missing_with_the_reason(home):
    source = pdf_source(url=None)
    photos = Source("photo", "manuals/blinds/photos", "2026-12-03", sha256="aa" * 32)
    reg = Registry([device(sources=[source, photos])])
    results = fetch_manuals(reg, lambda url: 1 / 0)
    assert [r.status for r in results] == ["missing", "missing"]
    assert all("no URL" in r.detail and not r.ok for r in results)


@pytest.mark.parametrize(
    ("served", "detail"),
    [("<html>moved</html>", "no longer serves a PDF"), (None, "could not fetch")],
)
def test_download_failures_are_reported_per_source(home, served, detail):
    def fetcher(url):
        if served is None:
            raise ValueError(f"could not fetch {url}: timed out")
        return served

    reg = Registry([device(sources=[pdf_source()])])
    (result,) = fetch_manuals(reg, fetcher)
    assert result.status == "failed" and detail in result.detail


def test_present_file_that_differs_from_its_hash_is_flagged_not_replaced(home):
    target = home / "manuals/blinds/guide.pdf"
    target.parent.mkdir(parents=True)
    target.write_bytes(make_pdf(["Edited by hand."]))
    reg = Registry([device(sources=[pdf_source()])])
    (result,) = fetch_manuals(reg, lambda url: PDF)
    assert result.status == "changed" and not result.ok
    assert target.read_bytes() != PDF


def test_web_sources_need_no_files(home):
    web = Source("web", "https://x.test/guide", "2026-12-03")
    assert fetch_manuals(Registry([device(sources=[web])]), lambda url: 1 / 0) == []


def test_remove_source_deletes_its_chunks_and_registry_entry(home):
    source = pdf_source()
    other = pdf_source("manuals/blinds/other.pdf", data=make_pdf(["Other manual."]))
    reg = Registry([device(sources=[source, other])], home / "home.yaml")
    index = ManualIndex(home / "index", DeterministicFakeEmbedding(size=16))
    index.add_records([record(source), record(other)])
    assert remove_source(reg, index, "blinds", source.location) == 1
    assert index.chunk_counts() == {("blinds", other.source_id): 1}
    assert [s.location for s in reg.get("blinds").sources] == [other.location]
    assert "manuals/blinds/guide.pdf" not in (home / "home.yaml").read_text()
    with pytest.raises(RegistryError, match="has no source"):
        remove_source(reg, index, "blinds", source.location)


def test_devices_report_says_what_to_do_about_each_source(home):
    indexed = pdf_source()
    (home / "manuals/blinds").mkdir(parents=True)
    (home / "manuals/blinds/guide.pdf").write_bytes(PDF)
    (home / "manuals/blinds/new.pdf").write_bytes(PDF)
    not_indexed = pdf_source("manuals/blinds/new.pdf", data=make_pdf(["New."]))
    gone = pdf_source("manuals/blinds/gone.pdf", data=make_pdf(["Gone."]))
    local_gone = pdf_source("manuals/blinds/vault.pdf", url=None, data=make_pdf(["V."]))
    reg = Registry(
        [
            device(sources=[indexed, not_indexed, gone, local_gone]),
            device("lamp"),
        ]
    )
    report = devices_report(reg, {("blinds", indexed.source_id): 12})
    assert "blinds  Smart blinds (Graywind 58509)" in report
    assert "12 chunks indexed" in report
    assert "not indexed: run just add-source blinds" in report
    assert "file missing: run just fetch-manuals" in report
    assert "file missing, and it has no URL" in report and "(local only)" in report
    assert "no manual registered" in report


def test_upstream_pdf_change_is_detected():
    source = pdf_source()
    assert upstream_pdf_changed(source, lambda url: PDF) is False
    assert upstream_pdf_changed(source, lambda url: make_pdf(["v2"])) is True
    assert upstream_pdf_changed(pdf_source(url=None), lambda url: PDF) is None
