"""Chroma index of manual chunks. Every search is filtered to one device, so
an answer can never cite another device's manual.

A search runs two rankings over the device's chunks and merges them:
- the embedding search, which finds a page that says the same thing in other
  words;
- a keyword ranking (BM25), which finds the page that uses the words asked
  for. In a long manual of look-alike pages (46 pages of "press this button,
  the blind jogs") the embedding search alone put every expected page in the
  top 4 for 11 of 22 test questions; merged with keywords, 16.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from hma.records import PageRecord

MAX_CHUNK_CHARS = 1500
CANDIDATES = 20  # how deep each ranking goes before the two are merged


# Words that say nothing about which page is meant. Left in, "the" and "is"
# give nearly every chunk a keyword rank, and a chunk ranked middling by both
# searches then beats the one page that has the exact term.
STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "me",
        "we",
        "they",
        "have",
        "has",
        "had",
        "not",
        "no",
        "should",
        "would",
        "could",
        "about",
        "into",
        "than",
        "up",
        "down",
        "out",
        "any",
        "all",
    ]
)


def _terms(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP_WORDS]


def keyword_ranking(query: str, texts: list[str]) -> list[int]:
    """Indexes of the texts that share a word with the query, best first (BM25).

    Rare words count for more, and a long text doesn't win by length alone.
    The statistics come from `texts` only: one device's chunks, rebuilt per
    search, which is cheap at the size of a home's manuals.
    """
    docs = [_terms(t) for t in texts]
    asked = set(_terms(query))
    if not docs or not asked:
        return []
    average = sum(len(d) for d in docs) / len(docs) or 1
    in_docs = Counter(term for d in docs for term in set(d))
    k1, b = 1.5, 0.75
    scores = []
    for d in docs:
        counts, score = Counter(d), 0.0
        for term in asked:
            if term in counts:
                idf = math.log(
                    1 + (len(docs) - in_docs[term] + 0.5) / (in_docs[term] + 0.5)
                )
                tf = counts[term]
                score += (
                    idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / average))
                )
        scores.append(score)
    ranked = sorted(range(len(docs)), key=lambda i: -scores[i])
    return [i for i in ranked if scores[i] > 0]


def merge_ranks(*rankings: list, k: int = 60) -> list:
    """Reciprocal rank fusion: an item scores 1 / (k + rank) in each ranking it
    appears in. Ties keep the order of the earlier ranking."""
    scores: dict = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + position)
    return sorted(scores, key=lambda item: -scores[item])  # sorted() is stable


def chunk_text(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """One chunk per page; long pages split on blank lines, keeping paragraphs whole."""
    if len(text) <= limit:
        return [text] if text.strip() else []
    chunks, current = [], ""
    for para in text.split("\n\n"):
        if current and len(current) + len(para) + 2 > limit:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current.strip():
        chunks.append(current)
    return chunks


def to_documents(record: PageRecord) -> list[tuple[str, Document]]:
    """Page text chunks, plus one chunk for the diagram description if any."""
    docs = []
    chunks = chunk_text(record.text)
    if record.has_diagram and record.diagram_description:
        chunks.append(f"Diagram on this page: {record.diagram_description}")
    for i, chunk in enumerate(chunks):
        metadata = {
            "device_id": record.device_id,
            "source_id": record.source_id,
            "source_type": record.source_type,
            "origin": record.origin,
            "page_number": record.page_number,
            "has_diagram": record.has_diagram,
            "image_path": record.image_path or "",  # Chroma metadata cannot hold None
            "chunk_index": i,
        }
        doc_id = f"{record.source_id}:{record.page_number}:{i}"
        docs.append((doc_id, Document(page_content=chunk, metadata=metadata)))
    return docs


def _chunk_key(metadata: dict) -> tuple[str, int, int]:
    return (metadata["source_id"], metadata["page_number"], metadata["chunk_index"])


class ManualIndex:
    def __init__(self, persist_dir: Path, embeddings, collection: str = "manuals"):
        client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.store = Chroma(
            collection_name=collection, embedding_function=embeddings, client=client
        )

    def add_records(self, records: list[PageRecord]) -> int:
        """Index records. Same ids overwrite, so re-adding a source never duplicates."""
        pairs = [pair for record in records for pair in to_documents(record)]
        if pairs:
            ids, docs = zip(*pairs, strict=True)
            self.store.add_documents(list(docs), ids=list(ids))
        return len(pairs)

    def delete_source(self, source_id: str) -> int:
        ids = self.store.get(where={"source_id": source_id})["ids"]
        if ids:
            self.store.delete(ids=ids)
        return len(ids)

    def search(self, device_id: str, query: str, k: int = 4) -> list[Document]:
        """The device's `k` best chunks for the query: embedding search and
        keyword ranking, merged (see the module docstring)."""
        where = {"device_id": device_id}
        depth = max(k, CANDIDATES)
        by_meaning = self.store.similarity_search(query, k=depth, filter=where)
        stored = self.store.get(where=where, include=["documents", "metadatas"])
        chunks = {
            _chunk_key(meta): Document(page_content=text, metadata=meta)
            for text, meta in zip(stored["documents"], stored["metadatas"], strict=True)
        }
        keys = list(chunks)
        by_words = keyword_ranking(query, [chunks[key].page_content for key in keys])
        merged = merge_ranks(
            [_chunk_key(d.metadata) for d in by_meaning],
            [keys[i] for i in by_words[:depth]],
        )
        return [chunks[key] for key in merged[:k]]

    def page_text(self, source_id: str, page_number: int) -> tuple[str, str | None]:
        """All chunk text for one page, and the device it belongs to."""
        got = self.store.get(
            where={"$and": [{"source_id": source_id}, {"page_number": page_number}]}
        )
        pairs = sorted(
            zip(got["metadatas"], got["documents"], strict=True),
            key=lambda p: p[0]["chunk_index"],
        )
        device = pairs[0][0]["device_id"] if pairs else None
        return "\n\n".join(text for _, text in pairs), device

    def count(self) -> int:
        return len(self.store.get()["ids"])

    def chunk_counts(self) -> dict[tuple[str, str], int]:
        """Chunks per (device id, source id)."""
        counts: dict[tuple[str, str], int] = {}
        for meta in self.store.get(include=["metadatas"])["metadatas"]:
            key = (meta["device_id"], meta["source_id"])
            counts[key] = counts.get(key, 0) + 1
        return counts
