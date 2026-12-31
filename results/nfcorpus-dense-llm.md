# nfcorpus-dense-llm

Dataset **nfcorpus** (test split): 3,633 documents, 323 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.3380 | 0.1609 | 0.3058 | 0.5290 | baseline |  |  | 104.7 | 207.5 |
| dense+llm | dense · bge-small-en-v1.5 · rerank llm@20 | **0.4028** | 0.1801 | 0.3058 | 0.6356 | +0.0648 [+0.0521, +0.0779] | 0.0001 * | 159/41 | 4048.0 | 12295.1 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | rerank |
|---|---:|---:|---:|---:|
| dense | 96.51 | 0.75 | 0.28 | - |
| dense+llm | 1111.32 | 1.20 | 0.31 | 2738.18 |
