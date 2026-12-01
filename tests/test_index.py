import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from hma.index import ManualIndex, chunk_text
from hma.records import PageRecord, sha256_hex


def record(device, source, page, text):
    return PageRecord(
        source_id=source,
        device_id=device,
        source_type="pdf",
        origin=f"{source}.pdf#p{page}",
        page_number=page,
        text=text,
        content_hash=sha256_hex(text),
    )


@pytest.fixture
def index(tmp_path):
    return ManualIndex(tmp_path / "index", DeterministicFakeEmbedding(size=32))


def test_search_only_returns_the_requested_device(index):
    index.add_records(
        [
            record("light", "s1", 1, "Wi-Fi needs 2.4GHz"),
            record("bridge", "s2", 1, "Wi-Fi"),
        ]
    )
    docs = index.search("light", "Wi-Fi", k=5)
    assert docs and {d.metadata["device_id"] for d in docs} == {"light"}


def test_metadata_matches_contract(index):
    index.add_records([record("light", "s1", 6, "Troubleshooting")])
    (doc,) = index.search("light", "Troubleshooting")
    assert set(doc.metadata) == {
        "device_id",
        "source_id",
        "source_type",
        "origin",
        "page_number",
        "has_diagram",
        "image_path",
        "chunk_index",
    }
    assert doc.metadata["origin"] == "s1.pdf#p6" and doc.metadata["page_number"] == 6


def test_readding_a_source_does_not_grow_the_index(index):
    pages = [record("light", "s1", n, f"page {n}") for n in (1, 2)]
    index.add_records(pages)
    index.add_records(pages)
    assert index.count() == 2


def test_delete_source_removes_only_that_source(index):
    index.add_records([record("light", "s1", 1, "a"), record("light", "s2", 1, "b")])
    assert index.delete_source("s1") == 1
    assert [d.metadata["source_id"] for d in index.search("light", "a", k=5)] == ["s2"]


def test_empty_page_is_not_indexed(index):
    assert index.add_records([record("light", "s1", 1, "   ")]) == 0


def test_long_page_splits_on_paragraphs():
    text = "\n\n".join(["x" * 900, "y" * 900, "z" * 100])
    chunks = chunk_text(text)
    assert len(chunks) == 2 and chunks[0] == "x" * 900
    assert "".join(chunks).replace("\n", "") == text.replace("\n", "")


def test_page_text_joins_chunks_and_names_device(index):
    long = "\n\n".join(["a" * 900, "b" * 900])
    index.add_records(
        [record("light", "s1", 3, long), record("light", "s1", 4, "other")]
    )
    text, device = index.page_text("s1", 3)
    assert text == "a" * 900 + "\n\n" + "b" * 900 and device == "light"
    assert index.page_text("s1", 99) == ("", None)
