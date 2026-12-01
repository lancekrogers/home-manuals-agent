import pytest

from hma.extract.pdf import extract_pdf
from hma.extract.vision import clean_transcription
from hma.records import page_numbers
from tests.pdf_fixture import make_pdf

TEXT = "Cannot connect to Wi-Fi: use a 2.4GHz network."


@pytest.fixture
def manual(tmp_path):
    path = tmp_path / "manual.pdf"
    path.write_bytes(make_pdf([TEXT, ""]))
    return path


class FakeTranscriber:
    name = "fake:vision"

    def __init__(self):
        self.calls = 0

    def __call__(self, image_path):
        self.calls += 1
        return "Transcribed page"


def test_text_layer_pages_and_origin(manual, tmp_path):
    records = extract_pdf(manual, "dev-1", image_dir=tmp_path / "pages")
    assert [r.page_number for r in records] == [1, 2]
    assert records[0].text == TEXT
    assert records[0].origin == "manual.pdf#p1"
    assert records[0].source_type == "pdf" and records[0].device_id == "dev-1"
    assert all(r.image_path and r.image_path.endswith(".png") for r in records)


def test_ids_and_hashes_are_stable(manual, tmp_path):
    first = extract_pdf(manual, "dev-1", image_dir=tmp_path / "pages")
    second = extract_pdf(manual, "dev-1", image_dir=tmp_path / "pages")
    assert first == second
    assert len(first[0].source_id) == 16


def test_empty_page_uses_vision_once_then_cache(manual, tmp_path):
    fake = FakeTranscriber()
    records = extract_pdf(manual, "d", image_dir=tmp_path / "p", transcribe=fake)
    again = extract_pdf(manual, "d", image_dir=tmp_path / "p", transcribe=fake)
    assert records[1].text == again[1].text == "Transcribed page"
    assert records[0].text == TEXT  # text-layer page never goes to the model
    assert fake.calls == 1


def test_page_range_limits_pages(manual, tmp_path):
    records = extract_pdf(manual, "d", pages="2", image_dir=tmp_path / "p")
    assert [r.page_number for r in records] == [2]


def test_missing_file_and_non_pdf(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.pdf"):
        extract_pdf(tmp_path / "nope.pdf", "d")
    not_pdf = tmp_path / "notes.pdf"
    not_pdf.write_text("hello")
    with pytest.raises(ValueError, match="not a PDF"):
        extract_pdf(not_pdf, "d", image_dir=tmp_path / "p")


@pytest.mark.parametrize(
    ("spec", "expected"), [(None, [1, 2, 3]), ("2-3", [2, 3]), ("1,3", [1, 3])]
)
def test_page_numbers(spec, expected):
    assert page_numbers(spec, 3) == expected


@pytest.mark.parametrize("bad", ["0-2", "2-9", "3-1"])
def test_page_numbers_out_of_range(bad):
    with pytest.raises(ValueError):
        page_numbers(bad, 3)


def test_clean_transcription_drops_image_placeholders():
    raw = "# Pairing\n\n![](imgs/img_in_image_box_1.jpg)\n\n\n\nStep 1"
    assert clean_transcription(raw) == "# Pairing\n\nStep 1"


def test_vision_flag_transcribes_pages_that_have_text(manual, tmp_path):
    fake = FakeTranscriber()
    records = extract_pdf(
        manual, "d", vision=True, image_dir=tmp_path / "p", transcribe=fake
    )
    assert [r.text for r in records] == ["Transcribed page", "Transcribed page"]
