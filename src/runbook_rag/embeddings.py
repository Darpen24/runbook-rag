"""Embeddings behind the standard LangChain interface.

HashingEmbeddings is an offline stand in: it hashes words and word pairs into a
fixed size vector. It matches shared words, not meaning, so paraphrases score
worse than they would with a real embedding model. Use it for tests and demos.
"""
from __future__ import annotations

import hashlib
import os
import re

import numpy as np
from langchain_core.embeddings import Embeddings

STOPWORDS = {
    "the", "a", "an", "is", "are", "to", "of", "and", "or", "in", "on", "for", "my", "i", "it",
    "with", "from", "this", "that", "have", "has", "can", "do", "does", "me", "we", "be", "how",
    "what", "when", "which", "if", "at", "by", "as", "you", "your", "should", "will", "must",
    "der", "die", "das", "den", "dem", "ein", "eine", "einen", "einem", "einer", "ist", "sind", "und",
    "oder", "ich", "mich", "mir", "mein", "meine", "sie", "ihr", "ihre", "nicht", "im", "zu", "zum", "zur",
    "von", "vom", "mit", "auf", "für", "es", "wir", "wie", "was", "wann", "wenn", "so", "nach", "kann",
}


def _terms(text: str) -> list[str]:
    words = [w for w in re.findall(r"[^\W_]+", text.lower()) if w not in STOPWORDS and len(w) > 1]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class HashingEmbeddings(Embeddings):
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vector = np.zeros(self.dim, dtype=np.float32)
        for term in _terms(text):
            digest = hashlib.md5(term.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


# Some models expect a short label in front of each text and score poorly without it.
# The first value goes before questions, the second before documents.
_PREFIXES = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "qwen3-embedding": (
        "Instruct: Given an IT support question, retrieve the guide that answers it\nQuery: ",
        "",
    ),
}


class PrefixedEmbeddings(Embeddings):
    """Adds the labels a model expects before passing the text on."""

    def __init__(self, inner: Embeddings, query_prefix: str, document_prefix: str):
        self.inner = inner
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(self.query_prefix + text)


def build_embeddings(provider: str, model: str | None = None, base_url: str | None = None) -> Embeddings:
    provider = provider.lower()
    if provider == "hashing":
        return HashingEmbeddings()
    if provider == "openai":
        if not model:
            raise ValueError("Set EMBEDDINGS_MODEL for the openai provider.")
        from langchain_openai import OpenAIEmbeddings  # needs langchain-openai

        options = {}
        if base_url:
            # Ollama and similar servers accept plain text only, not the token lists that the
            # client sends by default.
            options = {
                "base_url": base_url,
                "api_key": os.getenv("EMBEDDINGS_API_KEY") or "ollama",
                "check_embedding_ctx_length": False,
            }
        embeddings = OpenAIEmbeddings(model=model, **options)
        for name, prefixes in _PREFIXES.items():
            if model.split("/")[-1].startswith(name):
                return PrefixedEmbeddings(embeddings, *prefixes)
        return embeddings
    raise ValueError(f"Unknown embeddings provider: {provider}")
