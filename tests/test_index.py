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


# --- keyword search beside the embedding search --------------------------------

FILLER = [
    "Mount the bracket with two screws.",
    "Charge the battery before first use.",
    "Download the app and sign in.",
    "Choose a channel on the remote.",
    "Keep the unit away from water.",
]


def manual(device="blinds", source="s1", pages=30):
    """A manual long enough that one page can be lost in it."""
    return [
        record(device, source, n, f"{FILLER[n % len(FILLER)]} Step {n}.")
        for n in range(1, pages + 1)
    ]


def test_exact_term_is_found_wherever_the_embedding_search_ranks_it(index):
    """The fake embeddings rank at random, as a real model can for a code or a
    part name. The page that contains the words asked for must still come back."""
    index.add_records(
        [*manual(), record("blinds", "s1", 31, "Error E7: remove the signal blocker.")]
    )
    for question in ("What does E7 mean?", "where is the signal blocker"):
        pages = [d.metadata["page_number"] for d in index.search("blinds", question)]
        assert 31 in pages and len(pages) == 4
        by_meaning = index.store.similarity_search(
            question, k=4, filter={"device_id": "blinds"}
        )
        assert 31 not in [d.metadata["page_number"] for d in by_meaning]


def test_keyword_search_never_leaves_the_device(index):
    index.add_records(
        [*manual(), record("bridge", "s2", 1, "Error E7: restart the bridge.")]
    )
    docs = index.search("blinds", "What does E7 mean?", k=4)
    assert len(docs) == 4 and {d.metadata["device_id"] for d in docs} == {"blinds"}


def test_question_with_no_words_from_the_manual_gets_the_embedding_order(index):
    index.add_records(manual())
    plain = index.store.similarity_search(
        "zzz qqq", k=4, filter={"device_id": "blinds"}
    )
    found = index.search("blinds", "zzz qqq", k=4)
    assert [d.page_content for d in found] == [d.page_content for d in plain]


def test_search_returns_each_chunk_once(index):
    index.add_records(manual(pages=3))
    docs = index.search("blinds", "charge the battery", k=4)
    assert len(docs) == 3 and len({d.page_content for d in docs}) == 3


def test_keyword_ranking_prefers_rare_words_and_skips_non_matches():
    from hma.index import keyword_ranking

    texts = [
        "press the button",
        "press and hold the reset button for 16 seconds",
        "the blind jogs once",
    ]
    assert keyword_ranking("how do I reset it", texts) == [1]
    assert keyword_ranking("press the reset button", texts) == [1, 0]
    assert keyword_ranking("thermostat", texts) == []
    assert keyword_ranking("press", []) == []
    # "the" is in two of the texts and says nothing about which one is meant
    assert keyword_ranking("where is the", texts) == []
    assert keyword_ranking("what does the blind do", texts) == [2]


def test_merge_ranks_rewards_agreement_and_keeps_order_on_ties():
    from hma.index import merge_ranks

    assert merge_ranks(["a", "b", "c"], ["c", "a"]) == ["a", "c", "b"]
    assert merge_ranks(["a", "b"], []) == ["a", "b"]
    assert merge_ranks([], ["x"]) == ["x"]
