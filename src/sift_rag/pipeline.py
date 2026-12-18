"""End-to-end RAG: build retrievers, retrieve, rerank, answer with citations.

The answer step is grounded: the model may only cite passages it was given, and
it must say so when the context does not contain the answer. Citations are
checked after the call; any citation outside the retrieved set is dropped and
flagged, which is how hallucinated sources get caught.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from sift_rag.chunking import chunk_corpus
from sift_rag.embeddings import make_embedder
from sift_rag.llm import LLM
from sift_rag.rerankers import LLMReranker, Reranker, RerankingRetriever
from sift_rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, Retriever
from sift_rag.types import Document, Hit


def build_retrievers(
    docs: list[Document],
    embedder: str = "lsa",
    max_words: int = 120,
    reranker: Reranker | None = None,
) -> dict[str, Retriever]:
    chunks = chunk_corpus(docs, max_words=max_words)
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(chunks, make_embedder(embedder))
    hybrid = HybridRetriever([bm25, dense])
    out: dict[str, Retriever] = {"bm25": bm25, "dense": dense, "hybrid": hybrid}
    if reranker is not None:
        out["hybrid+rerank"] = RerankingRetriever(hybrid, reranker, candidates=30)
    return out


class GroundedAnswer(BaseModel):
    answer: str = Field(description="Answer using only the passages. Cite inline like [2].")
    citations: list[int] = Field(description="Passage numbers the answer relies on")
    answerable: bool = Field(description="False if the passages do not contain the answer")


@dataclass
class RAGAnswer:
    question: str
    answer: str
    answerable: bool
    sources: list[Hit]
    invalid_citations: list[int] = field(default_factory=list)


class RAGPipeline:
    SYSTEM = (
        "Answer the user's question using ONLY the numbered passages provided. "
        "Cite every claim with its passage number in square brackets. If the passages "
        "do not contain the answer, set answerable=false and say what is missing. "
        "Never use outside knowledge."
    )

    def __init__(self, retriever: Retriever, llm: LLM, k: int = 5) -> None:
        self.retriever = retriever
        self.llm = llm
        self.k = k

    def ask(self, question: str) -> RAGAnswer:
        hits = self.retriever.retrieve(question, self.k)
        context = "\n\n".join(
            f"[{i}] ({h.chunk.title}) {h.chunk.text}" for i, h in enumerate(hits, start=1)
        )
        out = self.llm.structured(
            system=self.SYSTEM,
            schema=GroundedAnswer,
            effort="medium",
            prompt=f"Passages:\n{context}\n\nQuestion: {question}",
        )
        valid = [c for c in out.citations if 1 <= c <= len(hits)]
        invalid = [c for c in out.citations if c not in valid]
        return RAGAnswer(
            question,
            out.answer,
            out.answerable,
            [hits[c - 1] for c in dict.fromkeys(valid)],
            invalid,
        )


def llm_reranker(llm: LLM) -> LLMReranker:
    return LLMReranker(llm)
