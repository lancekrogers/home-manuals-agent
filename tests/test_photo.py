import pytest
from PIL import Image

from hma.extract.photo import extract_photos, photo_paths


class FakeTranscriber:
    name = "fake"

    def __init__(self):
        self.seen = []

    def __call__(self, image_path):
        self.seen.append(image_path.name)
        return f"text of {image_path.name}"


def photo(path, size=(40, 20)):
    Image.new("RGB", size, "white").save(path)
    return path


def test_photos_are_naturally_ordered_and_transcribed(tmp_path):
    shots = tmp_path / "shots"
    shots.mkdir()
    for name in ["IMG_10.jpg", "IMG_2.jpg", "IMG_1.jpg"]:
        photo(shots / name)
    (shots / "notes.txt").write_text("ignore me")
    fake = FakeTranscriber()
    records = extract_photos(
        str(shots), "roam", image_dir=tmp_path / "pages", transcribe=fake
    )
    assert [r.origin for r in records] == ["IMG_1.jpg", "IMG_2.jpg", "IMG_10.jpg"]
    assert [r.page_number for r in records] == [1, 2, 3]
    assert records[0].text == "text of p1.png" and records[0].source_type == "photo"
    again = extract_photos(
        str(shots), "roam", image_dir=tmp_path / "pages", transcribe=fake
    )
    assert again == records and len(fake.seen) == 3  # cached


def test_comma_separated_files(tmp_path):
    a, b = photo(tmp_path / "b.png"), photo(tmp_path / "a.png")
    assert [p.name for p in photo_paths(f"{a},{b}")] == ["a.png", "b.png"]


def test_missing_and_unreadable_photos(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.jpg"):
        photo_paths(str(tmp_path / "nope.jpg"))
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image")
    with pytest.raises(ValueError, match="unreadable photo"):
        extract_photos(
            str(bad), "d", image_dir=tmp_path / "p", transcribe=FakeTranscriber()
        )


def test_empty_directory(tmp_path):
    with pytest.raises(ValueError, match="no photos"):
        photo_paths(str(tmp_path))


def test_heic_photo_is_transcribed(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif", reason="uv sync --extra heic")
    pillow_heif.register_heif_opener()
    Image.new("RGB", (64, 64), "white").save(tmp_path / "IMG_0001.HEIC")
    (record,) = extract_photos(
        str(tmp_path),
        "dev-1",
        image_dir=tmp_path / "pages",
        transcribe=lambda p: "text",
    )
    assert record.origin == "IMG_0001.HEIC" and record.text == "text"
    assert record.transcribed and Image.open(record.image_path).size == (64, 64)


def test_heic_without_the_decoder_says_what_to_install(tmp_path, monkeypatch):
    (tmp_path / "IMG_0001.heic").write_bytes(b"not decoded in this test")
    monkeypatch.setattr("hma.extract.photo.heic_supported", lambda: False)
    with pytest.raises(ValueError, match="uv sync --extra heic"):
        extract_photos(
            str(tmp_path),
            "dev-1",
            image_dir=tmp_path / "pages",
            transcribe=lambda p: "",
        )
