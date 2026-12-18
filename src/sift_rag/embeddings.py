"""Vector embedders.

* ``LSAEmbedder``  - TF-IDF + truncated SVD (latent semantic analysis). Learns a
  dense space from your own corpus, needs no downloads; the offline default.
* ``HashingEmbedder`` - stateless feature hashing; a sanity baseline.
* ``SentenceTransformerEmbedder`` - neural bi-encoder (``pip install .[neural]``),
  e.g. ``BAAI/bge-small-en-v1.5``. Best quality; downloads the model once.

All embedders return L2-normalised float32 rows so a dot product is cosine.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> Embedder: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim: int = 2048) -> None:
        self.vec = HashingVectorizer(
            n_features=dim,
            ngram_range=(1, 2),
            alternate_sign=False,
            stop_words="english",
            norm=None,
        )

    def fit(self, texts: list[str]) -> HashingEmbedder:
        return self

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(self.vec.transform(texts).toarray())

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class LSAEmbedder:
    name = "lsa"

    def __init__(self, dim: int = 256, seed: int = 0, max_features: int = 50_000) -> None:
        self.dim = dim
        self.tfidf = TfidfVectorizer(
            sublinear_tf=True,
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.9,
            max_features=max_features,
        )
        self.svd: TruncatedSVD | None = None
        self._proj: np.ndarray | None = None
        self.seed = seed

    def fit(self, texts: list[str]) -> LSAEmbedder:
        x = self.tfidf.fit_transform(texts)
        k = max(2, min(self.dim, x.shape[0] - 1, x.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(x)
        # sparse @ contiguous dense is ~100x faster per query than svd.transform here
        self._proj = np.ascontiguousarray(self.svd.components_.T, dtype=np.float32)
        return self

    def _project(self, texts: list[str]) -> np.ndarray:
        if self._proj is None:
            raise RuntimeError("call fit() first")
        return _normalise(self.tfidf.transform(texts).astype(np.float32) @ self._proj)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._project(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._project([text])[0]


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        batch_size: int = 64,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("pip install 'ai-engineer-portfolio[neural]'") from exc
        self.model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"
        self.query_prefix = query_prefix
        self.batch_size = batch_size

    def fit(self, texts: list[str]) -> SentenceTransformerEmbedder:
        return self

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(
            self.model.encode(
                texts, batch_size=self.batch_size, show_progress_bar=len(texts) > 1000
            )
        )

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self.model.encode([self.query_prefix + text]))[0]


def make_embedder(kind: str) -> Embedder:
    if kind == "lsa":
        return LSAEmbedder()
    if kind == "hashing":
        return HashingEmbedder()
    if kind.startswith("st:"):
        return SentenceTransformerEmbedder(kind[3:])
    if kind == "neural":
        return SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder {kind!r} (lsa | hashing | neural | st:<model>)")
