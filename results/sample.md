# sample

Dataset **sample** (test split): 30 documents, 24 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@5 | mrr@10 | hit@1 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| bm25 | bm25 | 0.8329 | 0.8958 | 0.8067 | 0.7083 | -0.1099 [-0.2220, -0.0074] | 0.0617 | 4/8 | 0.2 | 0.4 |
| dense | dense · bge-small-en-v1.5 | **0.9428** | 0.9375 | 0.9722 | 0.9583 | baseline |  |  | 19.4 | 79.3 |
| hybrid-rrf | hybrid · bge-small-en-v1.5 · rrf | 0.9016 | 0.9167 | 0.8948 | 0.8333 | -0.0412 [-0.1116, +0.0107] | 0.2627 | 4/4 | 11.8 | 83.3 |
| dense+ce | dense · bge-small-en-v1.5 · rerank cross-encoder@20 | 0.9310 | 0.9167 | 0.9583 | 0.9583 | -0.0118 [-0.1077, +0.0626] | 0.8174 | 5/4 | 2508.5 | 3211.8 |
| hybrid+ce | hybrid · bge-small-en-v1.5 · rrf · rerank cross-encoder@20 | 0.9310 | 0.9167 | 0.9583 | 0.9583 | -0.0118 [-0.1077, +0.0626] | 0.8174 | 5/4 | 3884.9 | 13758.1 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | bm25_search | fuse_dedup | embed_query | dense_search | rerank |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.17 | 0.03 | - | - | - |
| dense | - | 0.09 | 18.03 | 0.15 | - |
| hybrid-rrf | 0.22 | 0.12 | 11.16 | 0.14 | - |
| dense+ce | - | 0.08 | 14.61 | 0.14 | 2490.08 |
| hybrid+ce | 0.29 | 0.15 | 47.45 | 0.14 | 3827.93 |
