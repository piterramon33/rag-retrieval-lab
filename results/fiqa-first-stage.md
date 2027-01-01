# fiqa-first-stage

Dataset **fiqa** (test split): 57,638 documents, 648 judged queries. Baseline: **dense**.

| Run | Setup | recall@20 | recall@10 | ndcg@10 | recall@100 | Δ recall@20 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.5122 | 0.4396 | 0.3848 | 0.6866 | baseline |  |  | 171.9 | 469.0 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | **0.5219** | 0.4522 | 0.3763 | 0.6860 | +0.0097 [-0.0083, +0.0282] | 0.3120 | 71/61 | 283.7 | 787.3 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query recall@20. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | bm25_search |
|---|---:|---:|---:|---:|
| dense | 144.10 | 23.69 | 0.39 | - |
| hybrid-weighted | 102.15 | 22.34 | 1.09 | 133.35 |
