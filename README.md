# sift

[![CI](https://github.com/JeffreyEscobar/sift/actions/workflows/ci.yml/badge.svg)](https://github.com/JeffreyEscobar/sift/actions/workflows/ci.yml)

Retrieval-augmented question answering with vector embeddings, BM25, hybrid fusion and reranking, plus the part most RAG demos skip: an evaluation suite that tells you whether a change actually helped.

![sift eval on the bundled sample](docs/demo.gif)

```
documents -> sentence-aware chunks (120 words, 1-sentence overlap)
          -> BM25 index  ─┐
          -> vector index ┴─> reciprocal rank fusion (top 30) -> reranker -> top 5 -> grounded answer
```

## Quick start

```bash
git clone https://github.com/JeffreyEscobar/sift.git && cd sift
make install        # venv + package
make test           # 15 tests, a few seconds, no API key
make eval           # retrieval eval on the bundled sample
make eval-scifact   # same on SciFact (5,183 abstracts, 300 claims); downloads an 8 MB corpus once
```

Answering questions calls Claude. Sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`), then:

```bash
sift ask "I deleted a project by accident. Can I get it back?"
```

## How it works

**Embeddings.** Three options behind one interface. LSA (TF-IDF + SVD) is learned from your own corpus and needs no downloads. Feature hashing is there as a floor. Any sentence-transformers model works too: `--embedder neural` uses `BAAI/bge-small-en-v1.5`. Vectors are L2-normalised, so search is a dot product. Search is exact; past a few hundred thousand chunks you would put an ANN index behind the same `VectorIndex` class.

**Hybrid retrieval.** BM25 and dense results are merged with reciprocal rank fusion. RRF only looks at ranks, so there is no score normalisation to tune per corpus.

**Reranking.** The first stage is tuned for recall (top 30). A second stage reads the query and each passage together and reorders them. Two rerankers ship: a cross-encoder (`ms-marco-MiniLM-L-6-v2`) and a listwise Claude reranker that scores the whole shortlist in one call. If Claude skips a passage, that passage keeps its first-stage position instead of disappearing.

**Evaluation.** `sift eval` runs every stack on the same queries and reports hit@1, MRR@10, nDCG@10, recall@5 and recall@10, a 95% bootstrap interval on nDCG@10, a one-sided paired bootstrap p-value for "beats the first row", and p50 latency. It also prints the queries the best stack missed, which is usually where the next fix comes from.

**Grounded answers.** The answer step may only cite passages it was given. Citations are checked after the call, and any citation that points outside the retrieved set is dropped and reported.

## Results

SciFact dev set, 300 claims, offline embedder (`make eval-scifact`):

| system | hit@1 | MRR@10 | nDCG@10 | recall@10 | nDCG@10 95% CI |
|---|---|---|---|---|---|
| BM25 | 0.533 | 0.632 | 0.666 | 0.790 | [0.620, 0.710] |
| dense (LSA) | 0.287 | 0.397 | 0.440 | 0.604 | [0.395, 0.486] |
| hybrid (BM25 + LSA) | 0.417 | 0.518 | 0.558 | 0.710 | [0.513, 0.605] |

Hybrid is *worse* than BM25 alone here. SciFact claims share exact biomedical terms with their abstracts, which BM25 matches well, while LSA blurs those terms together. Fusing a strong retriever with a weak one drags the strong one down. Hybrid only pays off when the dense model is good, which is why the neural run exists.

On the bundled product-docs sample the picture flips. Queries there are paraphrased ("How do I move a project to another geography?" for a page about data residency), and dense recall@10 is 0.958 against BM25's 0.875.

Same 300 claims with a real embedding model (`BAAI/bge-small-en-v1.5`) and a cross-encoder reranker, run on a GitHub Actions CPU runner by the [benchmark workflow](.github/workflows/benchmark.yml):

| system | hit@1 | MRR@10 | nDCG@10 | recall@10 | nDCG@10 95% CI | p vs BM25 | p50 ms |
|---|---|---|---|---|---|---|---|
| BM25 | 0.533 | 0.632 | 0.666 | 0.790 | [0.620, 0.710] | - | 19 |
| dense (bge-small) | 0.620 | 0.692 | **0.719** | 0.830 | [0.675, 0.763] | 0.003 | 39 |
| hybrid (BM25 + bge-small) | 0.583 | 0.677 | 0.713 | 0.842 | [0.670, 0.753] | <0.001 | 79 |
| hybrid + cross-encoder | 0.607 | 0.690 | 0.718 | **0.845** | [0.675, 0.759] | 0.001 | 1,544 |

With a good dense model, every stack beats BM25 by a margin the significance test trusts. The fused and reranked stacks don't beat dense alone on nDCG, though: hybrid gains recall@10 and loses a little at the top of the list. The cross-encoder wins some of that back, but it was trained on MS MARCO web queries, not scientific claims, and on a CPU it costs 1.5 seconds per query. For this corpus I'd ship dense alone, or hybrid if recall@10 feeds a reranker that knows the domain.

Full tables are in [`docs/results/`](docs/results).

## Layout

```
src/sift_rag/chunking.py     sentence-aware chunking with overlap
src/sift_rag/embeddings.py   LSA, hashing and sentence-transformers embedders
src/sift_rag/retrievers.py   vector index, BM25, hybrid (RRF)
src/sift_rag/rerankers.py    cross-encoder and listwise Claude reranker
src/sift_rag/evaluation.py   metrics, bootstrap CI, paired significance test
src/sift_rag/pipeline.py     retrieve -> rerank -> grounded answer with citation checks
src/sift_rag/llm.py          Claude client (structured output, refusal fallback) and a scripted model for tests
```

## Notes

- `LLM.structured(system, prompt, schema)` returns a validated Pydantic object. Claude enforces the JSON schema on its side and Pydantic checks it again. `stop_reason` is checked for `refusal` and `max_tokens` before anything is parsed.
- Tests swap in a scripted model, so CI needs no API key.
- The bundled sample corpus is made up (a fictional cloud product). SciFact is CC BY-NC 2.0 and is downloaded at run time, not committed.

Python 3.11+, Anthropic SDK, scikit-learn, rank-bm25, NumPy, Pydantic, Typer. MIT license.
