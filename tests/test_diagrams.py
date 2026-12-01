from PIL import Image

from hma.extract.diagrams import DiagramOut, describe_diagrams
from hma.index import to_documents
from hma.records import PageRecord, sha256_hex


def record(image_path, text="Power / USB-C"):
    return PageRecord(
        source_id="s",
        device_id="roam-2",
        source_type="pdf",
        origin="roam2.pdf#p1",
        page_number=1,
        text=text,
        content_hash=sha256_hex(text),
        image_path=str(image_path) if image_path else None,
    )


class FakeDescriber:
    name = "fake:vision"

    def __init__(self, out):
        self.out, self.calls = out, 0

    def __call__(self, image_path):
        self.calls += 1
        return self.out


def png(tmp_path):
    path = tmp_path / "p1.png"
    Image.new("RGB", (10, 10), "white").save(path)
    return path


def test_diagram_page_gets_flag_and_description_once(tmp_path):
    fake = FakeDescriber(
        DiagramOut(has_diagram=True, description="USB-C port below the Power button")
    )
    first = describe_diagrams([record(png(tmp_path))], fake)
    second = describe_diagrams([record(png(tmp_path))], fake)
    assert first == second and fake.calls == 1  # cached
    assert first[0].has_diagram and "USB-C port below" in first[0].diagram_description


def test_page_without_diagram_keeps_no_description(tmp_path):
    fake = FakeDescriber(DiagramOut(has_diagram=False, description="app store badges"))
    (out,) = describe_diagrams([record(png(tmp_path))], fake)
    assert out.has_diagram is False and out.diagram_description is None


def test_records_without_png_are_skipped(tmp_path):
    fake = FakeDescriber(DiagramOut(has_diagram=True, description="x"))
    (out,) = describe_diagrams([record(tmp_path / "snapshot.html")], fake)
    assert fake.calls == 0 and out.has_diagram is False


def test_description_is_indexed_as_its_own_chunk(tmp_path):
    fake = FakeDescriber(
        DiagramOut(has_diagram=True, description="Mic button at the top")
    )
    (rec,) = describe_diagrams([record(png(tmp_path))], fake)
    docs = [doc for _, doc in to_documents(rec)]
    assert docs[-1].page_content == "Diagram on this page: Mic button at the top"
    assert all(d.metadata["has_diagram"] for d in docs)
