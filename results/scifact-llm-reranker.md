# scifact-llm-reranker

Dataset **scifact** (test split): 5,183 documents, 300 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.7201 | 0.8452 | 0.9533 | 0.6846 | baseline |  |  | 27.8 | 64.7 |
| dense+llm | dense · bge-small-en-v1.5 · rerank llm@20 | **0.7946** | 0.8720 | 0.9533 | 0.7733 | +0.0745 [+0.0505, +0.0996] | 0.0001 * | 76/20 | 2624.4 | 5018.9 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | rerank |
|---|---:|---:|---:|---:|
| dense | 26.27 | 0.77 | 0.26 | - |
| dense+llm | 99.28 | 1.23 | 0.36 | 2431.37 |
