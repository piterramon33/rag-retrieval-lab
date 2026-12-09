# nfcorpus

Dataset **nfcorpus** (test split): 3,633 documents, 323 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| bm25 | bm25 | 0.3103 | 0.1515 | 0.2326 | 0.5165 | -0.0278 [-0.0502, -0.0056] | 0.0137 * | 94/125 | 0.2 | 0.9 |
| dense | dense · bge-small-en-v1.5 | 0.3380 | 0.1609 | 0.3058 | 0.5290 | baseline |  |  | 29.2 | 79.3 |
| hybrid-rrf | hybrid · bge-small-en-v1.5 · rrf | 0.3549 | 0.1730 | 0.3147 | 0.5628 | +0.0169 [+0.0022, +0.0319] | 0.0224 * | 111/85 | 30.7 | 92.6 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | **0.3560** | 0.1714 | 0.3180 | 0.5654 | +0.0179 [+0.0053, +0.0309] | 0.0036 * | 110/79 | 47.1 | 138.9 |
| dense+ce | dense · bge-small-en-v1.5 · rerank cross-encoder@20 | 0.3498 | 0.1632 | 0.3058 | 0.5698 | +0.0118 [-0.0016, +0.0246] | 0.0696 | 110/86 | 3063.7 | 7243.2 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | bm25_search | fuse_dedup | embed_query | dense_search | rerank |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.15 | 0.09 | - | - | - |
| dense | - | 0.51 | 26.94 | 1.04 | - |
| hybrid-rrf | 0.86 | 0.80 | 26.55 | 0.98 | - |
| hybrid-weighted | 1.05 | 1.23 | 39.64 | 1.14 | - |
| dense+ce | - | 0.27 | 19.94 | 0.74 | 3042.03 |
