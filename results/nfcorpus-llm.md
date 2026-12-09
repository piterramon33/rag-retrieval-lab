# nfcorpus-llm

Dataset **nfcorpus** (test split): 3,633 documents, 323 judged queries. Baseline: **dense**.

| Run | Setup | ndcg@10 | recall@10 | recall@100 | mrr@10 | Δ ndcg@10 vs baseline [95% CI] | p | W/L | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| dense | dense · bge-small-en-v1.5 | 0.3380 | 0.1609 | 0.3058 | 0.5290 | baseline |  |  | 56.2 | 108.6 |
| hybrid-weighted | hybrid · bge-small-en-v1.5 · weighted a=0.5 | 0.3560 | 0.1714 | 0.3180 | 0.5654 | +0.0179 [+0.0053, +0.0309] | 0.0036 * | 110/79 | 60.4 | 113.2 |
| hybrid-weighted+llm | hybrid · bge-small-en-v1.5 · weighted a=0.5 · rerank llm@20 | **0.4153** | 0.1898 | 0.3180 | 0.6489 | +0.0773 [+0.0617, +0.0940] | 0.0001 * | 160/48 | 2118.0 | 3769.2 |

`*` p < 0.05, two-sided paired randomization test (10,000 sign flips) on per-query ndcg@10. W/L counts queries where the run beat / lost to the baseline. Latency is per query, end to end, after a warm-up query, on CPU.

## Latency by stage (p50 ms)

| Run | embed_query | dense_search | fuse_dedup | bm25_search | rerank |
|---|---:|---:|---:|---:|---:|
| dense | 52.45 | 1.11 | 0.48 | - | - |
| hybrid-weighted | 51.34 | 1.15 | 1.16 | 0.96 | - |
| hybrid-weighted+llm | 26.26 | 0.81 | 0.64 | 0.57 | 2082.79 |
