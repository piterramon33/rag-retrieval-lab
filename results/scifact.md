# scifact

Dataset **scifact** (test split): 5,183 documents, 300 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| bm25 | bm25 | 0.6681 | 0.7849 | 0.8859 | 0.6379 | -0.0520 [-0.0898, -0.0137] | 0.0085 * | 53/81 | 2.9 | 12.6 |
| dense | dense · bge-small-en-v1.5 | 0.7201 | 0.8452 | 0.9533 | 0.6846 | baseline |  |  | 23.3 | 50.2 |
| hybrid-rrf | hybrid · bge-small-en-v1.5 · rrf | 0.7107 | 0.8319 | 0.9683 | 0.6781 | -0.0094 [-0.0366, +0.0173] | 0.4933 | 53/46 | 25.4 | 53.6 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | **0.7360** | 0.8729 | 0.9717 | 0.7000 | +0.0159 [-0.0081, +0.0401] | 0.2025 | 57/47 | 28.9 | 61.4 |
| dense+ce | dense · bge-small-en-v1.5 · rerank cross-encoder@20 | 0.6988 | 0.8290 | 0.9533 | 0.6644 | -0.0213 [-0.0478, +0.0055] | 0.1116 | 44/59 | 3354.6 | 5053.0 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | bm25_search | fuse_dedup | embed_query | dense_search | rerank |
|---|---:|---:|---:|---:|---:|
| bm25 | 2.61 | 0.28 | - | - | - |
| dense | - | 0.31 | 21.24 | 0.82 | - |
| hybrid-rrf | 2.54 | 0.49 | 19.31 | 0.78 | - |
| hybrid-weighted | 2.68 | 0.70 | 22.78 | 0.84 | - |
| dense+ce | - | 0.30 | 20.72 | 0.86 | 3318.98 |
