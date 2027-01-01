# scifact-first-stage

Dataset **scifact** (test split): 5,183 documents, 300 judged queries. Baseline: **dense**.

| Run | Setup | recall@20 | recall@10 | ndcg@10 | recall@100 | Δ recall@20 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.8753 | 0.8452 | 0.7201 | 0.9533 | baseline |  |  | 2203.4 | 4897.8 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | **0.9142** | 0.8729 | 0.7360 | 0.9717 | +0.0389 [+0.0124, +0.0672] | 0.0054 * | 17/5 | 1240.1 | 3042.6 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query recall@20. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | bm25_search |
|---|---:|---:|---:|---:|
| dense | 2097.35 | 1.70 | 0.40 | - |
| hybrid-weighted | 1009.79 | 1.25 | 1.64 | 115.50 |
