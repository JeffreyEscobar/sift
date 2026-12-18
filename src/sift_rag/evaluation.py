"""Retrieval evaluation: standard IR metrics, bootstrap confidence intervals and
a paired significance test, so "hybrid + rerank is better" is a measured claim
rather than a vibe.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from sift_rag.retrievers import Retriever
from sift_rag.types import Query


def recall_at_k(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k


def hit_at_k(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: frozenset[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


METRICS = {
    "recall": recall_at_k,
    "precision": precision_at_k,
    "hit": hit_at_k,
    "mrr": reciprocal_rank,
    "ndcg": ndcg_at_k,
}


@dataclass
class EvalReport:
    name: str
    per_query: dict[str, np.ndarray] = field(default_factory=dict)  # metric -> scores
    latencies_ms: list[float] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)

    def mean(self, metric: str) -> float:
        return float(self.per_query[metric].mean())

    def ci95(self, metric: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
        scores = self.per_query[metric]
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(scores), size=(n_boot, len(scores)))
        means = scores[idx].mean(axis=1)
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    @property
    def p50_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 50))

    @property
    def p95_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 95))


def paired_bootstrap_pvalue(
    a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> float:
    """One-sided p-value that system ``b`` is NOT better than ``a`` on the same queries."""
    diff = b - a
    if np.allclose(diff, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    return float((boot <= 0).mean())


def evaluate(
    retriever: Retriever,
    queries: Sequence[Query],
    k_values: Sequence[int] = (1, 5, 10),
    keep_failures: int = 10,
) -> EvalReport:
    kmax = max(k_values)
    report = EvalReport(retriever.name)
    rows: dict[str, list[float]] = {f"{m}@{k}": [] for m in METRICS for k in k_values}
    for q in queries:
        started = time.perf_counter()
        hits = retriever.retrieve(q.text, kmax)
        report.latencies_ms.append((time.perf_counter() - started) * 1000)
        ranked = [h.doc_id for h in hits]
        for m, fn in METRICS.items():
            for k in k_values:
                rows[f"{m}@{k}"].append(fn(ranked, q.relevant, k))
        if not set(ranked[:kmax]) & q.relevant and len(report.failures) < keep_failures:
            report.failures.append(
                {"query": q.text, "expected": sorted(q.relevant), "got": ranked[:5]}
            )
    report.per_query = {key: np.array(v) for key, v in rows.items()}
    return report


def markdown_table(
    reports: Sequence[EvalReport],
    metrics: Sequence[str] = ("hit@1", "mrr@10", "ndcg@10", "recall@5", "recall@10"),
) -> str:
    base = reports[0]
    head = "| system | " + " | ".join(metrics) + " | nDCG@10 95% CI | p vs first | p50 ms |"
    sep = "|" + "---|" * (len(metrics) + 4)
    lines = [head, sep]
    for r in reports:
        lo, hi = r.ci95("ndcg@10")
        p = (
            "-"
            if r is base
            else "{:.3f}".format(
                paired_bootstrap_pvalue(base.per_query["ndcg@10"], r.per_query["ndcg@10"])
            )
        )
        cells = " | ".join(f"{r.mean(m):.3f}" for m in metrics)
        lines.append(f"| {r.name} | {cells} | [{lo:.3f}, {hi:.3f}] | {p} | {r.p50_ms:.1f} |")
    return "\n".join(lines)
