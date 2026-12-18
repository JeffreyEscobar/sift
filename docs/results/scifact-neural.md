# Retrieval eval: scifact

Embedder: `neural`, reranker: `cross-encoder`, queries: 300. Run on a GitHub Actions CPU runner ([benchmark workflow](../../.github/workflows/benchmark.yml), December 2026).

| system | hit@1 | mrr@10 | ndcg@10 | recall@5 | recall@10 | nDCG@10 95% CI | p vs first | p50 ms |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.533 | 0.632 | 0.666 | 0.733 | 0.790 | [0.620, 0.710] | - | 19.2 |
| dense[st:BAAI/bge-small-en-v1.5] | 0.620 | 0.692 | 0.719 | 0.770 | 0.830 | [0.675, 0.763] | 0.003 | 38.9 |
| hybrid(bm25+dense[st:BAAI/bge-small-en-v1.5]) | 0.583 | 0.677 | 0.713 | 0.775 | 0.842 | [0.670, 0.753] | 0.000 | 78.9 |
| hybrid(bm25+dense[st:BAAI/bge-small-en-v1.5])>>ce:ms-marco-MiniLM-L-6-v2 | 0.607 | 0.690 | 0.718 | 0.792 | 0.845 | [0.675, 0.759] | 0.001 | 1544.0 |
