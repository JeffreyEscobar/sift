"""Second-stage rerankers.

The first stage is cheap and recall-oriented (top 30-50). A reranker reads the
query and each candidate *together*, which is far more precise than comparing
two independently computed vectors, then reorders the shortlist.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from sift_rag.llm import LLM
from sift_rag.retrievers import Retriever
from sift_rag.types import Hit


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("pip install 'ai-engineer-portfolio[neural]'") from exc
        self.model = CrossEncoder(model_name)
        self.name = f"ce:{model_name.split('/')[-1]}"

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.chunk.indexed_text) for h in hits])
        order = sorted(zip(hits, scores, strict=True), key=lambda p: float(p[1]), reverse=True)
        return [Hit(h.chunk, float(s), self.name) for h, s in order[:k]]


class PassageScore(BaseModel):
    passage: int = Field(description="Passage number as shown in the prompt")
    score: int = Field(description="0 = irrelevant, 10 = directly and fully answers the query")


class RerankResult(BaseModel):
    scores: list[PassageScore]


class LLMReranker:
    """Listwise LLM reranker: one call scores the whole shortlist.

    Passages the model omits keep their first-stage order after the scored ones,
    so a partial answer degrades gracefully instead of dropping results.
    """

    SYSTEM = (
        "You are a search relevance judge. Score how well each passage answers the query. "
        "Judge relevance only; do not reward passages for being long. Score every passage."
    )

    def __init__(self, llm: LLM, max_chars: int = 900) -> None:
        self.llm = llm
        self.max_chars = max_chars
        self.name = "llm-rerank"

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        listing = "\n\n".join(
            f"[{i}] {h.chunk.indexed_text[: self.max_chars]}" for i, h in enumerate(hits)
        )
        result = self.llm.structured(
            system=self.SYSTEM,
            prompt=f"Query: {query}\n\nPassages:\n{listing}",
            schema=RerankResult,
            effort="low",
        )
        scored = {s.passage: s.score for s in result.scores if 0 <= s.passage < len(hits)}
        order = sorted(range(len(hits)), key=lambda i: (-scored.get(i, -1), i))
        return [Hit(hits[i].chunk, float(scored.get(i, -1)), self.name) for i in order[:k]]


class RerankingRetriever:
    """Retrieve ``candidates`` with a first stage, rerank, return top ``k``."""

    def __init__(self, base: Retriever, reranker: Reranker, candidates: int = 30) -> None:
        self.base = base
        self.reranker = reranker
        self.candidates = candidates
        self.name = f"{base.name}>>{reranker.name}"

    def retrieve(self, query: str, k: int = 10) -> list[Hit]:
        return self.reranker.rerank(query, self.base.retrieve(query, self.candidates), k)
