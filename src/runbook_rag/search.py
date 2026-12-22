"""Document search for other programs, for example incident-triage-agent."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.embeddings import Embeddings

from .index import FaissIndex
from .ingest import chunk_documents, load_documents


@dataclass(frozen=True)
class DocumentMatch:
    """A whole document, scored by its best matching passage."""

    source: str
    title: str
    text: str
    score: float


class DocumentSearch:
    """Keeps the index in memory, so it always matches the files and the embedding model."""

    def __init__(self, doc_dir: Path, embeddings: Embeddings, chunk_size: int = 500, chunk_overlap: int = 80):
        documents = load_documents(doc_dir)
        if not documents:
            raise FileNotFoundError(f"No markdown files found in {doc_dir}")
        self._documents = {d.metadata["source"]: d for d in documents}
        self._index = FaissIndex.build(chunk_documents(documents, chunk_size, chunk_overlap), embeddings)

    def search(self, question: str, k: int = 3) -> list[DocumentMatch]:
        best: dict[str, float] = {}
        for chunk, score in self._index.search(question, k=len(self._index.chunks)):
            source = chunk.metadata["source"]
            best[source] = max(score, best.get(source, -1.0))
        ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)[:k]
        return [
            DocumentMatch(s, self._documents[s].metadata["title"], self._documents[s].page_content, score)
            for s, score in ranked
        ]
