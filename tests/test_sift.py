import itertools

import numpy as np
import pytest

from sift_rag.chunking import chunk_document, split_sentences
from sift_rag.datasets import load_sample
from sift_rag.embeddings import HashingEmbedder, LSAEmbedder
from sift_rag.evaluation import (
    evaluate,
    hit_at_k,
    markdown_table,
    ndcg_at_k,
    paired_bootstrap_pvalue,
    recall_at_k,
    reciprocal_rank,
)
from sift_rag.llm import FakeLLM
from sift_rag.pipeline import RAGPipeline, build_retrievers
from sift_rag.rerankers import LLMReranker, RerankingRetriever
from sift_rag.retrievers import BM25Retriever, HybridRetriever, tokenize
from sift_rag.types import Chunk, Document, Hit


def test_sentence_split_keeps_numbers_together():
    text = "Version 2.5 shipped. It is fast! Is it stable? Yes."
    parts = [text[s:e] for s, e in split_sentences(text)]
    assert parts == ["Version 2.5 shipped.", "It is fast!", "Is it stable?", "Yes."]


def test_chunks_respect_budget_and_overlap():
    doc = Document("d", " ".join(f"Sentence number {i} has five words." for i in range(30)), "T")
    chunks = chunk_document(doc, max_words=25, overlap_sentences=1)
    assert len(chunks) > 3
    assert all(len(c.text.split()) <= 25 for c in chunks)
    for a, b in itertools.pairwise(chunks):
        assert b.text.startswith(a.text.split(". ")[-1])  # last sentence of a starts b


def test_chunking_rejects_tiny_budget():
    with pytest.raises(ValueError):
        chunk_document(Document("d", "x"), max_words=5)


def test_metrics_by_hand():
    ranked, rel = ["a", "b", "c", "d"], frozenset({"b", "d"})
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert hit_at_k(ranked, rel, 1) == 0.0
    assert reciprocal_rank(ranked, rel, 10) == 0.5
    expected = (1 / np.log2(3) + 1 / np.log2(5)) / (1 + 1 / np.log2(3))
    assert ndcg_at_k(ranked, rel, 10) == pytest.approx(expected)


def test_paired_bootstrap_detects_clear_win():
    a = np.zeros(50)
    b = np.ones(50)
    assert paired_bootstrap_pvalue(a, b) < 0.01
    assert paired_bootstrap_pvalue(b, a) > 0.99
    assert paired_bootstrap_pvalue(a, a) == 1.0


def test_embedders_are_normalised():
    texts = ["rate limits and 429 errors", "backups and restores", "encryption keys"]
    for emb in (HashingEmbedder(), LSAEmbedder(dim=2)):
        m = emb.fit(texts).embed_documents(texts)
        assert np.allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-5)


def test_tokenizer_stems_and_drops_stopwords():
    assert tokenize("The keys were rotated") == ["key", "rotat"]


@pytest.fixture(scope="module")
def sample():
    return load_sample()


def test_sample_retrieval_quality_floor(sample):
    docs, queries = sample
    retrievers = build_retrievers(docs)
    reports = {name: evaluate(r, queries) for name, r in retrievers.items()}
    # Regression guard: these floors are below current scores; a drop means a bug.
    assert reports["bm25"].mean("recall@10") >= 0.8
    assert reports["hybrid"].mean("recall@10") >= 0.9
    assert "| bm25 |" in markdown_table(list(reports.values()))


def test_hybrid_fuses_both_lists():
    chunks = [
        Chunk(f"c{i}", f"d{i}", t)
        for i, t in enumerate(["alpha beta", "gamma delta", "beta gamma", "epsilon"])
    ]

    class Fixed:
        def __init__(self, name, order):
            self.name, self.order = name, order

        def retrieve(self, q, k=10):
            return [Hit(chunks[i], 1.0) for i in self.order][:k]

    fused = HybridRetriever([Fixed("a", [0, 1, 2]), Fixed("b", [2, 3, 0])]).retrieve("q", 4)
    assert [h.doc_id for h in fused][:2] == ["d0", "d2"]  # in both lists -> top


def test_llm_reranker_reorders_and_tolerates_missing_scores(sample):
    docs, _ = sample
    base = BM25Retriever([Chunk(d.id, d.id, d.text, d.title) for d in docs])
    target = "d14"

    def handler(system, prompt, schema):
        # score the "Deleting a project" passage highest, omit some passages entirely
        lines = [ln for ln in prompt.splitlines() if ln.startswith("[")]
        scores = []
        for ln in lines[:3]:
            idx = int(ln[1 : ln.index("]")])
            scores.append({"passage": idx, "score": 10 if "Deleting a project" in ln else 2})
        return {"scores": scores}

    rr = RerankingRetriever(base, LLMReranker(FakeLLM(handler)), candidates=10)
    hits = rr.retrieve("Deleting a project", 5)
    assert hits[0].doc_id == target
    assert len(hits) == len(base.retrieve("Deleting a project", 10)[:5])  # nothing dropped


def test_rag_answer_drops_hallucinated_citations(sample):
    docs, _ = sample
    retriever = build_retrievers(docs)["hybrid"]
    llm = FakeLLM(
        lambda s, p, sch: {
            "answer": "Projects can be restored for 7 days [1] [9].",
            "citations": [1, 9],
            "answerable": True,
        }
    )
    out = RAGPipeline(retriever, llm, k=3).ask("I deleted a project, can I get it back?")
    assert out.invalid_citations == [9]
    assert [h.doc_id for h in out.sources] == ["d14"]
