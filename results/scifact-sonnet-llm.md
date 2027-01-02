# scifact-sonnet-llm

Dataset **scifact** (test split): 5,183 documents, 300 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.7201 | 0.8452 | 0.9533 | 0.6846 | baseline |  |  | 1248.1 | 2879.5 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | 0.7360 | 0.8729 | 0.9717 | 0.7000 | +0.0159 [-0.0081, +0.0401] | 0.2025 | 57/47 | 1651.5 | 3173.7 |
| hybrid-weighted+sonnet | hybrid · bge-small-en-v1.5 · weighted a=0.5 · rerank llm@20 | **0.8189** | 0.9092 | 0.9717 | 0.7955 | +0.0988 [+0.0702, +0.1284] | 0.0001 * | 87/22 | 3015.9 | 4094.6 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | bm25_search | rerank |
|---|---:|---:|---:|---:|---:|
| dense | 1201.13 | 1.16 | 0.35 | - | - |
| hybrid-weighted | 1378.53 | 1.34 | 1.13 | 147.97 | - |
| hybrid-weighted+sonnet | 208.23 | 1.18 | 1.03 | 30.61 | 2684.09 |
