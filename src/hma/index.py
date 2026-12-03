"""Chroma index of manual chunks. Every search is filtered to one device, so
an answer can never cite another device's manual."""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from hma.records import PageRecord

MAX_CHUNK_CHARS = 1500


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
        return self.store.similarity_search(query, k=k, filter={"device_id": device_id})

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
