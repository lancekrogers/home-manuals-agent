"""add_source graph with fake embeddings, a temp registry and a fake transcriber."""

import shutil
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from hma.index import ManualIndex
from hma.ingest.graph import build_ingest_graph
from hma.records import sha256_hex
from hma.registry import load_registry
from tests.pdf_fixture import make_pdf

ROOT = Path(__file__).resolve().parents[1]
WEB_HTML = (
    "<html><body><article><h1>Roam</h1><p>Blinking blue means Bluetooth pairing mode, "
    "and solid blue means a device is connected over Bluetooth.</p></article></body></html>"
)


PDF_BYTES = make_pdf(["Status light: flashing blue means Bluetooth pairing mode."])
PAGES = {
    "https://example.com/roam": WEB_HTML,
    "https://example.com/files/quick%20start.pdf": PDF_BYTES,
    "https://example.com/download?id=7": PDF_BYTES,
}
LAMP = "symfonisk-table-lamp"


def sources(registry, device=LAMP):
    return load_registry(registry, check_files=False).get(device).sources


class FakeTranscriber:
    name = "fake"

    def __call__(self, image_path):
        return "transcribed"


@pytest.fixture
def setup(tmp_path):
    registry = tmp_path / "home.yaml"
    shutil.copy(ROOT / "registry" / "home.yaml", registry)
    pdf = tmp_path / "roam-guide.pdf"
    pdf.write_bytes(
        make_pdf(["Status light: flashing green means ready to set up.", ""])
    )
    index = ManualIndex(tmp_path / "index", DeterministicFakeEmbedding(size=16))
    graph = build_ingest_graph(
        index,
        registry_path=registry,
        image_dir=tmp_path / "pages",
        manuals_dir=tmp_path / "manuals",
        transcribe=FakeTranscriber(),
        fetcher=lambda url: PAGES[url],
    )
    return graph, index, registry, pdf


def add(graph, **state):
    return graph.invoke({"source_type": "pdf", **state})


def test_adds_pdf_and_records_source_once(setup):
    graph, index, registry, pdf = setup
    first = add(graph, device_id="symfonisk-table-lamp", location=str(pdf))
    assert first["error"] is None
    assert first["result"]["pages"] == 2 and first["result"]["new_source"] is True
    second = add(graph, device_id="symfonisk-table-lamp", location=str(pdf))
    assert second["result"]["replaced"] == first["result"]["chunks"]
    assert second["result"]["new_source"] is False
    assert index.count() == first["result"]["chunks"]
    (source,) = sources(registry)
    # the file was outside the project's manuals folder, so it was copied in
    assert source.location == f"{registry.parent}/manuals/{LAMP}/roam-guide.pdf"
    assert Path(source.location).read_bytes() == pdf.read_bytes()
    assert source.sha256 == sha256_hex(pdf.read_bytes()) and source.url is None
    assert source.local_only


@pytest.mark.parametrize(
    ("state", "error"),
    [
        ({"device_id": "thermostat"}, "unknown device 'thermostat'"),
        (
            {"device_id": "symfonisk-table-lamp", "location": "nope.pdf"},
            "file not found: nope.pdf",
        ),
        (
            {
                "device_id": "symfonisk-table-lamp",
                "source_type": "fax",
                "location": "x",
            },
            "unsupported source type",
        ),
        (
            {
                "device_id": "symfonisk-table-lamp",
                "source_type": "web",
                "location": "x.pdf",
            },
            "not a web URL",
        ),
        (
            {
                "device_id": "symfonisk-table-lamp",
                "source_type": "photo",
                "location": "no/such/dir",
            },
            "photo not found",
        ),
    ],
)
def test_errors_stop_before_indexing(setup, state, error):
    graph, index, _, pdf = setup
    out = add(graph, **{"location": str(pdf), **state})
    assert error in out["error"]
    assert index.count() == 0


def test_non_pdf_file_reports_error(setup, tmp_path):
    graph, index, _, _ = setup
    bad = tmp_path / "notes.pdf"
    bad.write_text("not a pdf")
    out = add(graph, device_id="symfonisk-table-lamp", location=str(bad))
    assert "not a PDF" in out["error"] and index.count() == 0


def test_web_and_photo_routes_index_and_register(setup, tmp_path):
    from PIL import Image

    graph, _, registry, _ = setup
    web = add(
        graph,
        device_id="symfonisk-table-lamp",
        source_type="web",
        location="https://example.com/roam",
    )
    assert web["error"] is None and web["result"]["chunks"] >= 1
    shots = tmp_path / "shots"
    shots.mkdir()
    Image.new("RGB", (30, 30), "white").save(shots / "IMG_1.jpg")
    photo = add(
        graph,
        device_id="symfonisk-table-lamp",
        source_type="photo",
        location=str(shots),
    )
    assert photo["error"] is None and photo["result"]["pages"] == 1
    web_source, photo_source = sources(registry)
    assert (web_source.type, photo_source.type) == ("web", "photo")
    assert web_source.sha256 and not web_source.local_only
    assert photo_source.location == f"{tmp_path}/manuals/{LAMP}/shots"
    assert photo_source.local_only and photo_source.sha256


def test_url_that_serves_a_pdf_is_saved_and_indexed_as_a_pdf(setup, tmp_path):
    graph, index, registry, _ = setup
    url = "https://example.com/files/quick%20start.pdf"
    out = add(graph, device_id=LAMP, source_type="url", location=url)
    assert out["error"] is None and out["result"]["pages"] == 1
    (source,) = sources(registry)
    assert source.type == "pdf" and source.url == url
    assert source.location == f"{tmp_path}/manuals/{LAMP}/quick start.pdf"
    assert source.sha256 == sha256_hex(PDF_BYTES) and not source.local_only
    assert Path(source.location).read_bytes() == PDF_BYTES
    assert index.search(LAMP, "pairing", k=1)[0].metadata["origin"] == (
        "quick start.pdf#p1"
    )


def test_pdf_url_without_a_file_name_gets_one(setup, tmp_path):
    graph, _, registry, _ = setup
    url = "https://example.com/download?id=7"
    out = add(graph, device_id=LAMP, source_type="url", location=url)
    assert out["error"] is None
    assert sources(registry)[0].location.endswith(f"manuals/{LAMP}/download.pdf")


def test_url_of_a_web_page_stays_a_web_source(setup):
    graph, _, registry, _ = setup
    out = add(
        graph, device_id=LAMP, source_type="url", location="https://example.com/roam"
    )
    assert out["error"] is None
    assert sources(registry)[0].type == "web"


@pytest.mark.parametrize(
    ("kind", "url", "error"),
    [
        ("pdf", "https://example.com/roam", "expected a PDF"),
        ("web", "https://example.com/download?id=7", "serves a PDF, not a web page"),
    ],
)
def test_url_that_serves_the_other_kind_is_an_error(setup, kind, url, error):
    graph, index, registry, _ = setup
    out = add(graph, device_id=LAMP, source_type=kind, location=url)
    assert error in out["error"]
    assert index.count() == 0 and sources(registry) == []


def test_interrupted_download_leaves_nothing_behind(tmp_path, setup):
    _, index, registry, _ = setup

    def dropped(url):
        raise ValueError(f"could not fetch {url}: connection reset")

    graph = build_ingest_graph(
        index,
        registry_path=registry,
        image_dir=tmp_path / "pages",
        manuals_dir=tmp_path / "manuals",
        transcribe=FakeTranscriber(),
        fetcher=dropped,
    )
    out = add(graph, device_id=LAMP, source_type="url", location="https://x.test/a.pdf")
    assert "could not fetch" in out["error"]
    assert not (tmp_path / "manuals").exists() and index.count() == 0


def test_a_different_file_with_the_same_name_is_not_overwritten(setup, tmp_path):
    graph, _, _, pdf = setup
    assert add(graph, device_id=LAMP, location=str(pdf))["error"] is None
    other = tmp_path / "elsewhere" / "roam-guide.pdf"
    other.parent.mkdir()
    other.write_bytes(make_pdf(["A different manual."]))
    out = add(graph, device_id=LAMP, location=str(other))
    assert "already exists with different content" in out["error"]


def test_blank_source_is_an_error_not_an_empty_index(setup, tmp_path):
    class Blank(FakeTranscriber):
        def __call__(self, image_path):
            return ""

    _, index, registry, _ = setup
    graph = build_ingest_graph(
        index,
        registry_path=registry,
        image_dir=tmp_path / "pages",
        manuals_dir=tmp_path / "manuals",
        transcribe=Blank(),
    )
    blank = tmp_path / "blank.pdf"
    blank.write_bytes(make_pdf([""]))
    out = add(graph, device_id=LAMP, location=str(blank))
    assert "no text found" in out["error"] and index.count() == 0


def test_page_the_vision_model_gave_no_diagram_verdict_on_is_indexed_and_reported(
    tmp_path, setup
):
    _, index, registry, pdf = setup
    graph = build_ingest_graph(
        index,
        registry_path=registry,
        image_dir=tmp_path / "pages",
        manuals_dir=tmp_path / "manuals",
        transcribe=FakeTranscriber(),
        describe=lambda image_path: None,  # the model skipped its structured reply
    )
    out = add(graph, device_id=LAMP, location=str(pdf))
    assert out["error"] is None and out["result"]["chunks"] >= 1
    assert out["result"]["diagram_misses"] == [1, 2]
    assert out["result"]["diagrams"] == 0
