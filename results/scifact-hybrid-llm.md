# scifact-hybrid-llm

Dataset **scifact** (test split): 5,183 documents, 300 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.7201 | 0.8452 | 0.9533 | 0.6846 | baseline |  |  | 25.2 | 67.4 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | 0.7360 | 0.8729 | 0.9717 | 0.7000 | +0.0159 [-0.0081, +0.0401] | 0.2025 | 57/47 | 19.0 | 32.6 |
| hybrid-weighted+llm | hybrid · bge-small-en-v1.5 · weighted a=0.5 · rerank llm@20 | **0.8216** | 0.8976 | 0.9717 | 0.8003 | +0.1015 [+0.0714, +0.1331] | 0.0001 * | 83/19 | 2590.3 | 4561.3 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | bm25_search | rerank |
|---|---:|---:|---:|---:|---:|
| dense | 23.44 | 0.86 | 0.30 | - | - |
| hybrid-weighted | 14.84 | 0.82 | 0.64 | 2.34 | - |
| hybrid-weighted+llm | 10.51 | 0.85 | 0.50 | 1.81 | 2572.35 |
