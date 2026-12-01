"""add_source graph with fake embeddings, a temp registry and a fake transcriber."""

import shutil
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from hma.index import ManualIndex
from hma.ingest.graph import build_ingest_graph
from hma.registry import load_registry
from tests.pdf_fixture import make_pdf

ROOT = Path(__file__).resolve().parents[1]
WEB_HTML = (
    "<html><body><article><h1>Roam</h1><p>Blinking blue means Bluetooth pairing mode, "
    "and solid blue means a device is connected over Bluetooth.</p></article></body></html>"
)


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
        transcribe=FakeTranscriber(),
        fetcher=lambda url: WEB_HTML,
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
    sources = (
        load_registry(registry, check_files=False).get("symfonisk-table-lamp").sources
    )
    assert [s.location for s in sources] == [str(pdf)]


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
    kinds = [
        s.type
        for s in load_registry(registry, check_files=False)
        .get("symfonisk-table-lamp")
        .sources
    ]
    assert kinds == ["web", "photo"]
