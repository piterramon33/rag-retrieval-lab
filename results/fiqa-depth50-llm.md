# fiqa-depth50-llm

Dataset **fiqa** (test split): 57,638 documents, 300 judged queries. Baseline: **hybrid-weighted**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | 0.4139 | 0.4961 | 0.7273 | 0.4961 | baseline |  |  | 134.5 | 424.5 |
| hybrid-weighted+llm@50 | hybrid · bge-small-en-v1.5 · weighted a=0.5 · rerank llm@50 | **0.6341** | 0.6389 | 0.7273 | 0.7549 | +0.2202 [+0.1886, +0.2525] | 0.0001 * | 180/14 | 1940.5 | 2831.2 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | bm25_search | fuse_dedup | rerank |
|---|---:|---:|---:|---:|---:|
| hybrid-weighted | 26.93 | 5.75 | 37.81 | 0.73 | - |
| hybrid-weighted+llm@50 | 11.18 | 5.90 | 21.52 | 0.78 | 1899.94 |
