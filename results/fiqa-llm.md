# fiqa-llm

Dataset **fiqa** (test split): 57,638 documents, 648 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.3848 | 0.4396 | 0.6866 | 0.4649 | baseline |  |  | 14.2 | 19.1 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | 0.3763 | 0.4522 | 0.6860 | 0.4502 | -0.0085 [-0.0223, +0.0053] | 0.2372 | 146/187 | 27.3 | 52.8 |
| hybrid-weighted+llm | hybrid · bge-small-en-v1.5 · weighted a=0.5 · rerank llm@20 | **0.5043** | 0.5138 | 0.6860 | 0.6194 | +0.1195 [+0.1013, +0.1376] | 0.0001 * | 275/59 | 1351.4 | 1953.6 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | bm25_search | rerank |
|---|---:|---:|---:|---:|---:|
| dense | 8.47 | 5.38 | 0.22 | - | - |
| hybrid-weighted | 8.68 | 5.57 | 0.47 | 12.41 | - |
| hybrid-weighted+llm | 11.39 | 5.72 | 0.53 | 13.07 | 1317.67 |
