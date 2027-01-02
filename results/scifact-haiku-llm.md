# scifact-haiku-llm

Dataset **scifact** (test split): 5,183 documents, 300 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.7201 | 0.8452 | 0.9533 | 0.6846 | baseline |  |  | 158.0 | 1362.2 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | 0.7360 | 0.8729 | 0.9717 | 0.7000 | +0.0159 [-0.0081, +0.0401] | 0.2025 | 57/47 | 972.1 | 8299.6 |
| hybrid-weighted+haiku | hybrid · bge-small-en-v1.5 · weighted a=0.5 · rerank llm@20 | **0.8096** | 0.8992 | 0.9717 | 0.7857 | +0.0895 [+0.0614, +0.1194] | 0.0001 * | 82/21 | 3451.9 | 5499.1 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | bm25_search | rerank |
|---|---:|---:|---:|---:|---:|
| dense | 123.62 | 0.92 | 0.26 | - | - |
| hybrid-weighted | 440.99 | 1.52 | 0.93 | 198.77 | - |
| hybrid-weighted+haiku | 1105.02 | 1.33 | 1.52 | 119.71 | 2338.36 |
