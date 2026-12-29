# fiqa-dense-llm

Dataset **fiqa** (test split): 57,638 documents, 648 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.3848 | 0.4396 | 0.6866 | 0.4649 | baseline |  |  | 127.0 | 501.0 |
| dense+llm | dense · bge-small-en-v1.5 · rerank llm@20 | **0.4935** | 0.5052 | 0.6866 | 0.5973 | +0.1087 [+0.0932, +0.1249] | 0.0001 * | 267/40 | 1882.7 | 4410.0 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | rerank |
|---|---:|---:|---:|---:|
| dense | 106.36 | 14.89 | 0.39 | - |
| dense+llm | 129.30 | 7.97 | 0.35 | 1473.51 |
