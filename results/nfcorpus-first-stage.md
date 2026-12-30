# nfcorpus-first-stage

Dataset **nfcorpus** (test split): 3,633 documents, 323 judged queries. Baseline: **dense**.

| Run | Setup | recall@20 | recall@10 | ndcg@10 | recall@100 | Δ recall@20 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.2021 | 0.1609 | 0.3380 | 0.3058 | baseline |  |  | 372.4 | 1560.7 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | **0.2099** | 0.1714 | 0.3560 | 0.3180 | +0.0079 [-0.0010, +0.0183] | 0.1079 | 62/56 | 158.7 | 557.2 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query recall@20. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | bm25_search |
|---|---:|---:|---:|---:|
| dense | 337.16 | 0.98 | 0.27 | - |
| hybrid-weighted | 134.27 | 1.09 | 0.71 | 0.62 |
