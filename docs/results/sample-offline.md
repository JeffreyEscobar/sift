# Retrieval eval: sample

Embedder: `lsa`, reranker: `none`, queries: 24

| system | hit@1 | mrr@10 | ndcg@10 | recall@5 | recall@10 | nDCG@10 95% CI | p vs first | p50 ms |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.625 | 0.733 | 0.762 | 0.875 | 0.875 | [0.611, 0.888] | - | 0.1 |
| dense[lsa] | 0.583 | 0.722 | 0.768 | 0.861 | 0.958 | [0.642, 0.877] | 0.417 | 0.5 |
| hybrid(bm25+dense[lsa]) | 0.583 | 0.722 | 0.770 | 0.875 | 0.958 | [0.648, 0.879] | 0.408 | 0.8 |
