"""Retrievers: dense (vector), sparse (BM25) and hybrid (reciprocal rank fusion).

Each retriever scores chunks; results can be collapsed to one hit per document
(the best chunk) because relevance judgements are usually per document.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from sift_rag.embeddings import Embedder
from sift_rag.types import Chunk, Hit

_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    for suffix in ("ations", "ation", "ingly", "ings", "ing", "ies", "ied", "ed", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix in ("ies", "ied") else "")
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int = 10) -> list[Hit]: ...


def collapse_to_documents(hits: Sequence[Hit], k: int) -> list[Hit]:
    seen: set[str] = set()
    out: list[Hit] = []
    for hit in hits:
        if hit.doc_id in seen:
            continue
        seen.add(hit.doc_id)
        out.append(hit)
        if len(out) == k:
            break
    return out


class VectorIndex:
    """Exact cosine search over a normalised float32 matrix.

    Exact search is the right call up to a few hundred thousand chunks; past that,
    swap this class for an ANN index (HNSW/IVF) behind the same interface.
    """

    def __init__(self, chunks: list[Chunk], matrix: np.ndarray) -> None:
        if len(chunks) != matrix.shape[0]:
            raise ValueError("one embedding row per chunk is required")
        self.chunks = chunks
        self.matrix = matrix.astype(np.float32)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores = self.matrix @ query_vec.astype(np.float32)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def save(self, path: Path) -> None:
        np.savez_compressed(path, matrix=self.matrix, ids=np.array([c.id for c in self.chunks]))


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        texts = [c.indexed_text for c in chunks]
        embedder.fit(texts)
        self.embedder = embedder
        self.index = VectorIndex(chunks, embedder.embed_documents(texts))
        self.name = f"dense[{embedder.name}]"

    def retrieve(self, query: str, k: int = 10) -> list[Hit]:
        q = self.embedder.embed_query(query)
        raw = self.index.search(q, k * 4)
        hits = [Hit(self.index.chunks[i], s, self.name) for i, s in raw]
        return collapse_to_documents(hits, k)


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.indexed_text) for c in chunks], k1=k1, b=b)

    def retrieve(self, query: str, k: int = 10) -> list[Hit]:
        terms = tokenize(query)
        if not terms:
            return []
        scores = self.bm25.get_scores(terms)
        n = min(k * 4, len(scores))
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top])]
        hits = [Hit(self.chunks[int(i)], float(scores[i]), self.name) for i in top if scores[i] > 0]
        return collapse_to_documents(hits, k)


class HybridRetriever:
    """Reciprocal rank fusion: score = sum_r w_r / (rrf_k + rank_r).

    RRF ignores raw score scales (BM25 is unbounded, cosine is [-1, 1]), so no
    per-corpus normalisation tuning is needed.
    """

    def __init__(
        self,
        retrievers: list[Retriever],
        weights: list[float] | None = None,
        rrf_k: int = 60,
        depth: int = 50,
    ) -> None:
        self.retrievers = retrievers
        self.weights = weights or [1.0] * len(retrievers)
        self.rrf_k = rrf_k
        self.depth = depth
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def retrieve(self, query: str, k: int = 10) -> list[Hit]:
        fused: dict[str, float] = {}
        best: dict[str, Hit] = {}
        for retriever, weight in zip(self.retrievers, self.weights, strict=True):
            for rank, hit in enumerate(retriever.retrieve(query, self.depth), start=1):
                fused[hit.doc_id] = fused.get(hit.doc_id, 0.0) + weight / (self.rrf_k + rank)
                best.setdefault(hit.doc_id, hit)
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Hit(best[d].chunk, s, self.name) for d, s in ranked]
