import pytest

from hma.extract.pdf import extract_pdf, pages_to_transcribe, text_layer_problem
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


GOOD = "Press and hold the button until the light flashes, then open the app."
# what the Graywind guide's text layer holds where the page says "We are a group of..."
SHIFTED = " ".join(["Vd Zqd Z fqnto ne rddjdqr enq odqedbs khed"] * 6)


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (GOOD, None),
        ("Orange Light Flashing\nOut o\ue01d power:", "unmapped characters"),
        ("WHY GRAYWIND\ufffd", "unmapped characters"),
        ('Press " " or " " to pick a channel', "empty quotes"),
        ("Hold “ ” for 6s", "empty quotes"),
        ('Press "A" "B" then "C"', None),  # adjacent quoted names are not empty
        (SHIFTED, "no recognisable words"),
        ("H60A1 2400lm 2200K-6500K", None),  # too few words to judge
    ],
)
def test_text_layer_problem(text, problem):
    found = text_layer_problem(text)
    assert found is None if problem is None else problem in found


def test_one_page_with_unmapped_characters_sends_the_whole_document():
    texts = {1: GOOD, 2: "Be\ue01dore adjusting the speed, set the limits.", 3: ""}
    reasons = pages_to_transcribe(texts)
    assert set(reasons) == {1, 2, 3}
    assert reasons[1] == "unmapped characters on page 2"
    assert reasons[3] == "no text layer"


def test_a_page_with_empty_quotes_is_transcribed_alone():
    assert set(pages_to_transcribe({1: GOOD, 2: 'Press " " twice'})) == {2}
    assert pages_to_transcribe({1: GOOD}) == {}


def test_garbled_text_layer_is_replaced_by_the_transcription(tmp_path):
    path = tmp_path / "garbled.pdf"
    path.write_bytes(make_pdf([SHIFTED, GOOD]))
    vision = FakeTranscriber()
    garbled, good = extract_pdf(
        path, "dev-1", image_dir=tmp_path / "pages", transcribe=vision
    )
    assert garbled.text == "Transcribed page" and garbled.transcribed
    assert good.text == GOOD and not good.transcribed
    assert vision.calls == 1


@pytest.mark.parametrize(
    "raw",
    [
        "```markdown\n# Status\n\nBlue: charged\n```",
        "```\n# Status\n\nBlue: charged\n```\n",
        "# Status\n\nBlue: charged",
    ],
)
def test_clean_transcription_removes_a_wrapping_code_fence(raw):
    assert clean_transcription(raw) == "# Status\n\nBlue: charged"


def test_clean_transcription_keeps_a_fence_inside_the_page():
    text = "Run:\n\n```\nreset\n```\n\nThen wait."
    assert clean_transcription(text) == text
