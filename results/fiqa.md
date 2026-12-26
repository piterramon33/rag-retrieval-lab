# fiqa

Dataset **fiqa** (test split): 57,638 documents, 648 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| bm25 | bm25 | 0.2329 | 0.2950 | 0.5187 | 0.2890 | -0.1519 [-0.1767, -0.1270] | 0.0001 * | 91/311 | 26.5 | 139.3 |
| dense | dense · bge-small-en-v1.5 | 0.3848 | 0.4396 | 0.6866 | 0.4649 | baseline |  |  | 14.5 | 19.6 |
| hybrid-rrf | hybrid · bge-small-en-v1.5 · rrf | 0.3489 | 0.4211 | 0.6858 | 0.4238 | -0.0359 [-0.0541, -0.0180] | 0.0002 * | 158/195 | 29.9 | 59.7 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | 0.3763 | 0.4522 | 0.6860 | 0.4502 | -0.0085 [-0.0223, +0.0053] | 0.2372 | 146/187 | 30.1 | 58.5 |
| dense+ce | dense · bge-small-en-v1.5 · rerank cross-encoder@20 | **0.3882** | 0.4512 | 0.6866 | 0.4628 | +0.0034 [-0.0118, +0.0190] | 0.6559 | 153/159 | 1354.6 | 1813.1 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | bm25_search | fuse_dedup | embed_query | dense_search | rerank |
|---|---:|---:|---:|---:|---:|
| bm25 | 26.06 | 0.29 | - | - | - |
| dense | - | 0.23 | 8.87 | 5.38 | - |
| hybrid-rrf | 13.48 | 0.37 | 9.88 | 5.55 | - |
| hybrid-weighted | 13.28 | 0.52 | 9.82 | 5.73 | - |
| dense+ce | - | 0.24 | 10.64 | 5.77 | 1337.35 |
