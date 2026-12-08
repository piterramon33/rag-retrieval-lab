# scifact-bge-reranker

Dataset **scifact** (test split): 5,183 documents, 300 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | **0.7201** | 0.8452 | 0.9533 | 0.6846 | baseline |  |  | 102.1 | 294.4 |
| dense+bge-reranker | dense · bge-small-en-v1.5 · rerank bge-reranker-base@20 | 0.7116 | 0.8429 | 0.9533 | 0.6762 | -0.0085 [-0.0335, +0.0160] | 0.5005 | 52/57 | 17378.4 | 42739.6 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | rerank |
|---|---:|---:|---:|---:|
| dense | 97.46 | 1.21 | 0.33 | - |
| dense+bge-reranker | 26.88 | 0.79 | 0.30 | 17355.45 |
