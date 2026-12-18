# Retrieval eval: scifact

Embedder: `lsa`, reranker: `none`, queries: 300

| system | hit@1 | mrr@10 | ndcg@10 | recall@5 | recall@10 | nDCG@10 95% CI | p vs first | p50 ms |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.533 | 0.632 | 0.666 | 0.733 | 0.790 | [0.620, 0.710] | - | 28.7 |
| dense[lsa] | 0.287 | 0.397 | 0.440 | 0.518 | 0.604 | [0.395, 0.486] | 1.000 | 0.9 |
| hybrid(bm25+dense[lsa]) | 0.417 | 0.518 | 0.558 | 0.627 | 0.710 | [0.513, 0.605] | 1.000 | 29.3 |
