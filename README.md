# rag-retrieval-lab

**A RAG pipeline built to be measured: local vector embeddings, BM25 + dense hybrid search, cross-encoder and LLM reranking, and an evaluation harness that tells you whether a change actually helped.**

Most RAG tutorials stop at "it returns something plausible". This repo treats retrieval as the part to engineer: every component sits behind a small interface, and one YAML file runs a grid of setups over a public benchmark. You get nDCG, recall, MRR and MAP, a paired significance test against a baseline, and the latency of each stage, per query.

## Features

- **Local embeddings, no API key.** `BAAI/bge-small-en-v1.5` (or any fastembed model) through ONNX on the CPU. Queries and documents are encoded with their own methods (`query_embed` vs `embed`), as BGE-style models expect. Embedding matrices are cached on disk, so re-running an experiment skips corpus encoding.
- **Exact vector search.** Brute-force cosine search on a numpy matrix: recall numbers reflect the embedding model, not approximate-nearest-neighbour error.
- **BM25** (Okapi, Lucene-style IDF) on an inverted index, with no extra dependency.
- **Hybrid fusion:** reciprocal rank fusion or a weighted sum of min-max-normalised scores.
- **Sentence-aware chunking** with overlap. Retrieval runs over chunks, but results are returned per document (the best chunk wins), so metrics against document-level relevance labels stay correct.
- **Rerankers:** a local cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`, Apache-2.0), a listwise LLM reranker (Claude with structured JSON output), and a lexical baseline. Only the top `rerank_depth` candidates are reranked.
- **Evaluation harness:** nDCG@k (graded, linear gain, comparable with published BEIR numbers), Recall@k, MRR@k, MAP@k, Precision@k and Hit@k. Each run is compared with the baseline using a paired randomization test (10,000 sign flips), a bootstrap 95% CI and per-query win/loss counts. Latency is reported per stage (p50 / p95).
- **Answer generation with citations:** retrieved passages are numbered, the model cites them as `[n]`, and the CLI shows which sources were cited.
- **Offline by design for tests:** a deterministic hashing embedder, a lexical reranker and a fake LLM. The test suite and CI need no network and no model downloads.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> E[Embed query<br/>bge-small · ONNX]
    Q --> B[BM25<br/>inverted index]
    E --> V[Vector index<br/>exact cosine]
    V --> F{Fusion<br/>RRF · weighted}
    B --> F
    F --> D[Best chunk<br/>per document]
    D --> R[Rerank top N<br/>cross-encoder · LLM]
    R --> H[Ranked documents]
    H --> G[Answer with<br/>citations · Claude]
    H --> M[Metrics vs qrels<br/>nDCG · recall · MRR · MAP]
    M --> S[Significance vs baseline<br/>+ latency per stage]

    C[(Corpus)] --> K[Chunker] --> EC[Embed chunks<br/>cached on disk] --> V
    K --> B
```

| Module | What it does |
|---|---|
| [`chunking.py`](src/raglab/chunking.py) | Sentence-aware chunks with word overlap |
| [`embeddings.py`](src/raglab/embeddings.py) | `Embedder` interface, fastembed models, hashing fake, on-disk cache |
| [`index.py`](src/raglab/index.py) / [`bm25.py`](src/raglab/bm25.py) | Exact cosine index, Okapi BM25 |
| [`fusion.py`](src/raglab/fusion.py) | Reciprocal rank fusion, weighted score fusion |
| [`rerankers.py`](src/raglab/rerankers.py) | Cross-encoder, listwise LLM, lexical |
| [`retriever.py`](src/raglab/retriever.py) | `RetrievalConfig` + the pipeline, with per-stage timings |
| [`metrics.py`](src/raglab/metrics.py) / [`stats.py`](src/raglab/stats.py) | IR metrics, randomization test, bootstrap CI |
| [`experiment.py`](src/raglab/experiment.py) | YAML experiment grid → JSON + Markdown report |
| [`generation.py`](src/raglab/generation.py) / [`llm.py`](src/raglab/llm.py) | Cited answers; Anthropic and fake providers |

## Results

All numbers below come from runs in this repo. The full output is in [`results/`](results/), and each table can be reproduced with the command above it. The hardware is a 4-core laptop CPU (Intel i5-1135G7) running other work at the same time.

### At a glance

nDCG@10 on the three BEIR test sets. All rerankers reorder the top 20.

| Setup | SciFact | NFCorpus | FiQA |
|---|---:|---:|---:|
| BM25 | 0.668 | 0.310 | 0.233 |
| Dense (bge-small) | 0.720 | 0.338 | 0.385 |
| Hybrid, weighted | 0.736 | 0.356 | 0.376 |
| Dense + MiniLM cross-encoder | 0.699 | 0.350 | 0.388 |
| Dense + Claude | 0.795 | 0.403 | 0.494 |
| **Hybrid, weighted + Claude** | **0.822** | **0.415** | **0.504** |

- **Claude reranking is the largest gain on every dataset:** +14%, +23% and +31% over dense. The small MiniLM cross-encoder is within ±0.021 of dense everywhere.
- **Whether BM25 helps depends on the corpus.** Weighted hybrid beats dense on SciFact (not significantly) and NFCorpus (significantly), and loses slightly on FiQA, where BM25 is far behind.
- **Pick a reranker's first stage by recall at the rerank depth.** Claude on hybrid candidates beats Claude on dense ones by +0.027 on SciFact (p = 0.02), +0.012 on NFCorpus (p = 0.04) and +0.011 on FiQA (p = 0.17), even on FiQA where dense alone ranks better. Per query, the gap in recall@20 between the two candidate sets tracks the gap in Claude's score at r = 0.81, 0.80 and 0.84. When both top 20s hold the same number of relevant documents, the two Claude runs differ by about 0.
- **A deeper rerank helps, at least on FiQA.** Going from the top 20 to the top 50 of weighted hybrid adds recall of +0.038 on SciFact (0.914 to 0.952), +0.058 on NFCorpus (0.210 to 0.268) and +0.092 on FiQA (0.522 to 0.614). Those are local numbers from the `*-first-stage.yaml` configs, with no API calls. On the first 300 FiQA test queries, Claude reranking the top 50 (`configs/fiqa-depth50-llm.yaml`) scores nDCG@10 **0.634**, against 0.572 for the top 20 on the same queries: +0.062 (95% CI +0.040 to +0.085, p < 0.001, better on 75 queries, worse on 42). These 300 queries are easier than the full set (weighted hybrid alone scores 0.414 on them, 0.376 on all 648), so compare the gap, not the absolute scores, with the table. It cost $13.20 for 300 requests, none failed: $0.044 per query, 2.4 times the depth-20 run. Latency stayed at 1.9 s p50. SciFact and NFCorpus at depth 50 are not run; their recall gains are smaller.
- **A cheaper reranker is nearly as good, at least on SciFact.** Repeating the best SciFact setup with only the model changed, Claude Sonnet 5.6 scores 0.819 and Claude Haiku 5.5 0.810, against 0.822 for Opus 5.5; neither gap is significant (p = 0.72 and 0.08). That keeps 97% and 86% of Opus's gain over hybrid alone, for half and about 1/36 of the cost per query ($0.018 and $0.0009, against $0.034). NFCorpus and FiQA have not been run with the cheaper models.
- **Cost:** about $9–12 per dataset for each Claude run, $0.018–0.034 per query. SciFact and NFCorpus are public, so Claude may have seen them in training; treat the size of its gains as an upper bound until repeated on your own data.

### BEIR SciFact

`uv run raglab eval configs/scifact.yaml`: 5,183 scientific abstracts, 300 test claims with expert relevance labels. All settings were fixed before the run; nothing was tuned on these queries. Full output: [`results/scifact.md`](results/scifact.md), [`results/scifact.json`](results/scifact.json). The bge-reranker row is a follow-up run, `uv run raglab eval configs/scifact-bge-reranker.yaml`, with the same first stage and depth ([`results/scifact-bge-reranker.md`](results/scifact-bge-reranker.md)). So are the two Claude rows: `uv run raglab eval configs/scifact-llm-reranker.yaml` reranks dense ([`results/scifact-llm-reranker.md`](results/scifact-llm-reranker.md)), and `uv run raglab eval configs/scifact-hybrid-llm.yaml` reranks weighted hybrid ([`results/scifact-hybrid-llm.md`](results/scifact-hybrid-llm.md)). The Sonnet and Haiku rows repeat that hybrid run with only the model changed: `configs/scifact-sonnet-llm.yaml` with `LLM_MODEL=claude-sonnet-5-6` ([`results/scifact-sonnet-llm.md`](results/scifact-sonnet-llm.md)), and `configs/scifact-haiku-llm.yaml` with `LLM_MODEL=claude-haiku-5-5` and `ANTHROPIC_FALLBACKS=off` ([`results/scifact-haiku-llm.md`](results/scifact-haiku-llm.md)).

| Run | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Δ nDCG@10 vs dense [95% CI] | p | W/L | p50 latency |
|---|---:|---:|---:|---:|---|---:|---|---:|
| BM25 | 0.668 | 0.785 | 0.886 | 0.638 | −0.052 [−0.090, −0.014] | **0.009** | 53/81 | 3 ms |
| Dense (bge-small) | 0.720 | 0.845 | 0.953 | 0.685 | baseline | | | 23 ms |
| Hybrid, RRF | 0.711 | 0.832 | 0.968 | 0.678 | −0.009 [−0.037, +0.017] | 0.49 | 53/46 | 25 ms |
| Hybrid, weighted (α = 0.5) | 0.736 | 0.873 | **0.972** | 0.700 | +0.016 [−0.008, +0.040] | 0.20 | 57/47 | 29 ms |
| Dense + MiniLM cross-encoder@20 | 0.699 | 0.829 | 0.953 | 0.664 | −0.021 [−0.048, +0.006] | 0.11 | 44/59 | 3.4 s |
| Dense + bge-reranker-base@20 | 0.712 | 0.843 | 0.953 | 0.676 | −0.009 [−0.034, +0.016] | 0.50 | 52/57 | 17 s |
| Dense + Claude Opus 5.5 listwise@20 | 0.795 | 0.872 | 0.953 | 0.773 | +0.074 [+0.050, +0.100] | **0.0001** | 76/20 | 2.6 s |
| **Hybrid, weighted + Claude Opus 5.5 listwise@20** | **0.822** | **0.898** | **0.972** | **0.800** | +0.101 [+0.071, +0.133] | **0.0001** | 83/19 | 2.6 s |
| Hybrid, weighted + Claude Sonnet 5.6 listwise@20 | 0.819 | **0.909** | **0.972** | 0.796 | +0.099 [+0.070, +0.128] | **0.0001** | 87/22 | 3.0 s |
| Hybrid, weighted + Claude Haiku 5.5 listwise@20 | 0.810 | 0.899 | **0.972** | 0.786 | +0.090 [+0.061, +0.119] | **0.0001** | 82/21 | 3.5 s |

What the numbers support:

- **The baselines line up with published figures.** BM25 at 0.668 and bge-small at 0.720 are close to what BEIR and the MTEB leaderboard report for SciFact. That is a useful check that chunking, deduplication and the metric code are right.
- **Dense beats BM25 among the local setups.** Dense retrieval wins on nDCG@10 (p = 0.009) and finds more of the relevant abstracts in the top 100 (0.953 vs 0.886).
- **Weighted hybrid is the best local setup, but not significantly.** It leads the local setups on every metric, by +0.016 nDCG@10 and +0.028 recall@10, yet the confidence interval still includes zero. RRF, the usual default, does slightly worse than dense alone. How the two scores are combined matters more than whether you combine them.
- **Neither cross-encoder beat dense retrieval alone.** `ms-marco-MiniLM-L-6-v2` made rankings worse, losing on 59 queries and winning on 44. It is trained on web search queries; SciFact pairs scientific claims with abstracts, and the dense model already ranks them better than this small reranker does.
- **A much larger reranker closed most of the gap, but not all of it.** `BAAI/bge-reranker-base` (a 1.1 GB model) scored 0.712, +0.013 above MiniLM on the same 300 queries (95% CI −0.008 to +0.034, p = 0.25, better on 55 queries and worse on 41), and still 0.009 below dense alone (p = 0.50). It costs about 17 s per query on this CPU (p95 43 s), five times MiniLM's 3.3 s. The lesson is to measure a reranker on your own data before adding it: on this corpus neither one pays for its latency.
- **Listwise reranking with Claude is the only reranker that helps, and by a wide margin.** Claude Opus 5.5 (medium effort) reorders the same 20 dense candidates in one request per query and lifts nDCG@10 from 0.720 to 0.795: +0.074 (95% CI +0.050 to +0.100, p < 0.001), better on 76 queries and worse on 20. On the same queries it beats MiniLM by +0.096 (84/16) and bge-reranker-base by +0.083 (82/19), both p < 0.001, and it clears the best local setup, weighted hybrid, by 0.059. Most of the gain is in ordering: MRR@10 rises by +0.089 and recall@10 by only +0.027. Recall@100 cannot change, since only the top 20 are reordered; a better first stage is the way to lift that ceiling.
- **A better first stage helps Claude further.** Reranking the top 20 of weighted hybrid instead of dense is the best SciFact setup: nDCG@10 0.822, +0.101 over dense (95% CI +0.071 to +0.133, 83/19) and +0.086 over weighted hybrid alone (76/24), both p < 0.001. Against Claude on dense candidates the gain is smaller but still significant: +0.027 (95% CI +0.005 to +0.052, p = 0.02, better on 25 queries, worse on 18). The reason is which abstracts reach Claude. A local follow-up (`uv run raglab eval configs/scifact-first-stage.yaml`, no API calls, [`results/scifact-first-stage.md`](results/scifact-first-stage.md)) shows hybrid's top 20 holds more of the relevant abstracts: recall@20 0.914 vs 0.875, +0.039 (95% CI +0.012 to +0.067, p = 0.005). The candidate sets differ on only 22 of the 300 queries, and those account for the whole gain. On the 17 where hybrid's top 20 holds more relevant abstracts, Claude scores 0.637 higher from hybrid and is never worse. On the 5 where dense's holds more, it scores 0.473 higher from dense and is never better. On the other 278 the two Claude runs differ by 0.001. Per query, the recall@20 gap and the Claude gap correlate at 0.81. The same check on FiQA gives the same picture (see below). Claude turns the better candidates into recall@10 0.898 and MRR@10 0.800. The two stages are worth more together than either alone. The plain weighted hybrid run reproduced its earlier 0.736 exactly.
- **A cheaper model keeps almost all of the gain.** Same 20 hybrid candidates, same prompt, medium effort; only the model changes. Over weighted hybrid alone, Opus 5.5 adds +0.086 nDCG@10, Sonnet 5.6 +0.083 (97% of Opus's gain) and Haiku 5.5 +0.074 (86%), all p < 0.001. Neither cheaper model is significantly behind Opus on the same queries: Sonnet −0.003 (95% CI −0.018 to +0.011, p = 0.72, better on 21 queries, worse on 27) and Haiku −0.012 (95% CI −0.026 to +0.001, p = 0.08, 19/29). Sonnet has the best recall@10 of any SciFact run, 0.909. Sonnet cost $5.39 for the 300 queries ($0.018 each, half of Opus) and Haiku $0.28 ($0.0009 each, about 1/36 of Opus). Sonnet had no failed calls; Haiku had 2, which kept the hybrid order (the log doesn't record why). Both wrote more output than Opus at the same effort (48 k and 71 k tokens against 13.5 k), which is mostly thinking, but input dominates the bill. The rerank step took 2.7 s (Sonnet) and 2.3 s (Haiku) at p50, against 2.6 s for Opus. The total latency in the table is higher because the laptop was busier during these runs. Haiku's gap to Opus is close to significant, so on harder data it may lose more; this is one dataset.
- **What it costs.** Each Claude run is about $10. For the dense run: 301 requests (300 queries plus a warm-up), none failed. They used 2.46 M input tokens (about 8,200 per query, the 20 passages clipped to 160 words each) and 13.5 k output tokens, about $10.10 at list prices, or $0.034 per query. Latency is 2.6 s at p50 and 5.0 s at p95, mostly network and model time, and faster than bge-reranker-base running on this laptop's CPU. SciFact is a public dataset, so the model may have seen it during training; treat the size of the gain as an upper bound until it is repeated on your own data. The hybrid run used 300 requests (the warm-up answer was reused from the disk cache), 2.46 M input and 13.5 k output tokens, $10.09, with the same 2.6 s p50 latency (4.6 s p95).

Run time on the laptop: about 60 minutes to embed the corpus the first time (cached afterwards), then 19 minutes for all five runs, 17 of them in the cross-encoder. The bge-reranker run took 1 h 48 min, and each Claude run about 15 minutes.

### BEIR NFCorpus

`uv run raglab eval configs/nfcorpus.yaml`: 3,633 medical abstracts from PubMed and 323 test queries written by lay people (NutritionFacts.org titles and questions), with graded relevance. Queries average 38 relevant documents each, with a median of 16. The local setups and settings are the same as for SciFact, fixed before the run. The Claude row is `uv run raglab eval configs/nfcorpus-llm.yaml`. It runs the best SciFact pipeline unchanged: Claude reranks the top 20 of weighted hybrid. That pipeline was chosen from the SciFact results before any NFCorpus number was seen. A follow-up (`uv run raglab eval configs/nfcorpus-dense-llm.yaml`) gives Claude the dense top 20 instead, with everything else the same. Full output: [`results/nfcorpus.md`](results/nfcorpus.md), [`results/nfcorpus-llm.md`](results/nfcorpus-llm.md), [`results/nfcorpus-dense-llm.md`](results/nfcorpus-dense-llm.md).

| Run | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Δ nDCG@10 vs dense [95% CI] | p | W/L | p50 latency |
|---|---:|---:|---:|---:|---|---:|---|---:|
| BM25 | 0.310 | 0.152 | 0.233 | 0.517 | −0.028 [−0.050, −0.006] | **0.014** | 94/125 | 0.2 ms |
| Dense (bge-small) | 0.338 | 0.161 | 0.306 | 0.529 | baseline | | | 29 ms |
| Hybrid, RRF | 0.355 | 0.173 | 0.315 | 0.563 | +0.017 [+0.002, +0.032] | **0.022** | 111/85 | 31 ms |
| Hybrid, weighted (α = 0.5) | 0.356 | 0.171 | **0.318** | 0.565 | +0.018 [+0.005, +0.031] | **0.004** | 110/79 | 47 ms |
| Dense + MiniLM cross-encoder@20 | 0.350 | 0.163 | 0.306 | 0.570 | +0.012 [−0.002, +0.025] | 0.07 | 110/86 | 3.1 s |
| Dense + Claude Opus 5.5 listwise@20 | 0.403 | 0.180 | 0.306 | 0.636 | +0.065 [+0.052, +0.078] | **0.0001** | 159/41 | 4.0 s |
| **Hybrid, weighted + Claude Opus 5.5 listwise@20** | **0.415** | **0.190** | **0.318** | **0.649** | +0.077 [+0.062, +0.094] | **0.0001** | 160/48 | 2.1 s |

What the numbers support:

- **The baselines line up with published figures.** BM25 at 0.310 and bge-small at 0.338 are close to the roughly 0.32 and 0.34 reported for NFCorpus by BEIR and the MTEB leaderboard.
- **Hybrid helps here, and significantly.** Both fusions beat dense by about +0.018 (p < 0.05). On SciFact only weighted fusion came out ahead, and not significantly. Lay questions about nutrition share fewer words with the abstracts than SciFact claims do, but where they do overlap, BM25 adds signal the small embedding model misses.
- **MiniLM is roughly neutral.** It gains +0.012 (p = 0.07), compared with −0.021 on SciFact. It is still no match for Claude, which beats it by +0.066 (141/51, p < 0.001).
- **The best SciFact pipeline carries over.** Claude on weighted hybrid scores nDCG@10 0.415. That is +0.077 over dense (95% CI +0.062 to +0.094, better on 160 queries, worse on 48) and +0.059 over weighted hybrid alone (150/44), both p < 0.001. In relative terms the gain is larger than on SciFact: +23% over dense, compared with +14%. MRR@10 rises from 0.529 to 0.649, so the first useful abstract appears earlier. Recall@10 stays low (0.190) for every setup, because a query with 38 relevant documents cannot fit them in 10 results. Recall@100 is fixed by the first stage, since Claude reorders only the top 20.
- **A written-down prediction, half right.** Before running Claude on dense candidates here, a local check (`uv run raglab eval configs/nfcorpus-first-stage.yaml`, no API calls, [`results/nfcorpus-first-stage.md`](results/nfcorpus-first-stage.md)) gives recall@20 of 0.210 for hybrid and 0.202 for dense: +0.008 (95% CI −0.001 to +0.018, p = 0.11). The two top 20s hold a different number of relevant abstracts on 118 of the 323 queries (hybrid more on 62, dense more on 56). On SciFact and FiQA, the recall@20 gap predicted the gap between Claude on the two candidate sets (see the FiQA section). That predicted Claude on the dense top 20 would score slightly below 0.415, with no significant difference, and the prediction was committed before the run. The direction and size were right: Claude on dense scores 0.403, 0.0125 below hybrid. The significance was not: the gap is small but significant (95% CI −0.025 to −0.001, p = 0.04, better on 74 queries, worse on 77). Query by query the pattern holds again. The recall@20 gap and the Claude gap correlate at 0.80, and on the 205 queries where both top 20s hold the same number of relevant abstracts, the two Claude runs differ by 0.001. What the prediction missed is an asymmetry. Where hybrid's top 20 holds more relevant abstracts (62 queries), Claude gains 0.122 from hybrid, but where dense's holds more (56 queries), it gains only 0.065 from dense. So hybrid's extra finds count for more. The obvious explanation does not hold. NFCorpus grades relevance (11,758 judgments of 1, 576 of 2), and nDCG@10 weights the highly relevant abstracts more, so hybrid's extra finds might be the grade-2 ones. A local script ([`scripts/nfcorpus_grades.py`](scripts/nfcorpus_grades.py), no API calls) counts the grades in each top 20 and finds the opposite. Overall, dense's top 20s hold 5 more grade-2 abstracts than hybrid's. On the queries where dense holds more relevant abstracts, its extras lean toward grade 2, yet Claude still gains less from them. A grade-weighted count tracks the Claude gap no better than a plain count (correlation 0.53 for both). Recall@20 tracks it much better (0.80), probably because it divides by each query's number of relevant abstracts, as nDCG@10 effectively does too. The asymmetry is the same effect as the small but significant overall gap, and its cause is still open. Claude on dense still beats dense alone by +0.065 (159/41) and MiniLM by +0.053 (127/50), both p < 0.001.
- **What it costs.** There were 323 requests (the warm-up answer came from the disk cache) and none failed. They used 2.52 M input tokens (about 7,800 per query) and 16 k output tokens, $10.39 at list prices, or $0.032 per query. Latency is 2.1 s at p50 and 3.8 s at p95. The dense run sent 285 requests with no failures. The other 39 queries had the same top 20 in the same order as in the hybrid run, so their answers came from the disk cache for free. It used 2.23 M input and 14.8 k output tokens, $9.23. Its 4.0 s p50 latency reflects a busier laptop; the Claude step itself took 2.7 s. NFCorpus is public too, so the training-data caveat from SciFact applies here as well.

Run time on the laptop: about 2 h 45 min to embed the corpus the first time while the laptop was busy with other work (NFCorpus abstracts are longer than SciFact's), then 20 minutes for the five local runs, 19 of them in the cross-encoder. The Claude run took 15 minutes.

### BEIR FiQA

`uv run raglab eval configs/fiqa.yaml`: 57,638 answers from a personal-finance Q&A forum and 648 test questions, about 2.6 relevant answers each. It is the largest corpus here, 11 times SciFact's. The local setups and settings are again the ones used for SciFact, and the Claude row (`uv run raglab eval configs/fiqa-llm.yaml`) runs the same SciFact pipeline unchanged: Claude reranks the top 20 of weighted hybrid. Because dense turned out to be the better first stage here, a follow-up run (`uv run raglab eval configs/fiqa-dense-llm.yaml`) gives Claude the dense top 20 instead, with everything else the same. Full output: [`results/fiqa.md`](results/fiqa.md), [`results/fiqa-llm.md`](results/fiqa-llm.md), [`results/fiqa-dense-llm.md`](results/fiqa-dense-llm.md).

| Run | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | Δ nDCG@10 vs dense [95% CI] | p | W/L | p50 latency |
|---|---:|---:|---:|---:|---|---:|---|---:|
| BM25 | 0.233 | 0.295 | 0.519 | 0.289 | −0.152 [−0.177, −0.127] | **0.0001** | 91/311 | 27 ms |
| Dense (bge-small) | 0.385 | 0.440 | **0.687** | 0.465 | baseline | | | 15 ms |
| Hybrid, RRF | 0.349 | 0.421 | 0.686 | 0.424 | −0.036 [−0.054, −0.018] | **0.0002** | 158/195 | 30 ms |
| Hybrid, weighted (α = 0.5) | 0.376 | 0.452 | 0.686 | 0.450 | −0.009 [−0.022, +0.005] | 0.24 | 146/187 | 30 ms |
| Dense + MiniLM cross-encoder@20 | 0.388 | 0.451 | **0.687** | 0.463 | +0.003 [−0.012, +0.019] | 0.66 | 153/159 | 1.4 s |
| Dense + Claude Opus 5.5 listwise@20 | 0.494 | 0.505 | **0.687** | 0.597 | +0.109 [+0.093, +0.125] | **0.0001** | 267/40 | 1.9 s |
| **Hybrid, weighted + Claude Opus 5.5 listwise@20** | **0.504** | **0.514** | 0.686 | **0.619** | +0.119 [+0.101, +0.138] | **0.0001** | 275/59 | 1.4 s |

What the numbers support:

- **The baselines line up with published figures.** BM25 at 0.233 and bge-small at 0.385 are close to the roughly 0.24 and 0.40 reported for FiQA by BEIR and the MTEB leaderboard.
- **Hybrid does not help here.** Forum questions and answers are worded differently, so BM25 is far behind dense (−0.152), and mixing it in costs nDCG@10: RRF loses 0.036 (p < 0.001) and weighted fusion 0.009 (not significant). Weighted hybrid was slightly ahead on SciFact and significantly ahead on NFCorpus, so whether lexical search adds signal depends on the corpus.
- **MiniLM changes almost nothing** (+0.003, p = 0.66, better on 153 queries and worse on 159).
- **Claude gives its largest gain of the three datasets.** On the weighted hybrid top 20 it scores nDCG@10 0.504: +0.128 over weighted hybrid alone (95% CI +0.111 to +0.146, better on 291 queries, worse on 45), +0.119 over dense (275/59) and +0.116 over MiniLM (283/56), all p < 0.001. That is +31% over dense, compared with +14% on SciFact and +23% on NFCorpus. MRR@10 rises from 0.450 to 0.619, so the first useful answer moves up the list. Recall@100 is fixed by the first stage.
- **Starting Claude from the better first stage does not help.** Dense beats weighted hybrid on nDCG@10 here, so the follow-up run gives Claude the dense top 20 instead. It scores 0.494: +0.109 over dense (267/40) and +0.105 over MiniLM (263/46), both p < 0.001, but 0.011 *below* Claude on hybrid candidates (95% CI −0.026 to +0.004, p = 0.17, better on 106 queries and worse on 114). The two are statistically tied, and the hybrid version is the one that comes out ahead.
- **What decides it is how many relevant answers reach the reranker.** A local follow-up (`uv run raglab eval configs/fiqa-first-stage.yaml`, no API calls, [`results/fiqa-first-stage.md`](results/fiqa-first-stage.md)) measures recall@20, the share of relevant answers among the 20 candidates Claude sees. Hybrid has 0.522 and dense 0.512: +0.010 (95% CI −0.008 to +0.028, p = 0.31), the same direction and size as the gap between the two Claude runs, and just as far from significant. Query by query the link is strong. The difference in recall@20 between the two candidate sets tracks the difference in Claude's nDCG@10 with a correlation of 0.84. On the 71 queries where the hybrid top 20 holds more relevant answers, Claude scores 0.354 higher from hybrid. On the 61 where dense holds more, it scores 0.283 higher from dense. On the 516 where both hold the same number, the two Claude runs differ by only 0.002. Claude orders whatever it is given about equally well, so the order a first stage produces hardly matters, but what it lets into the top 20 does. A first stage meant to feed a reranker should be chosen on recall at the rerank depth, not on its own nDCG@10. Here the two are close enough that either works. On SciFact the same check gives a correlation of 0.81, and there hybrid's recall@20 lead is large enough to be significant, as is the Claude gain that follows from it.
- **What it costs.** The hybrid run made 648 requests (the warm-up answer came from the disk cache) and none failed. Forum answers are shorter than abstracts, so each request is smaller: 2.86 M input tokens (about 4,400 per query) and 31.5 k output tokens, $12.06 at list prices, or $0.019 per query. Latency is 1.4 s at p50 and 2.0 s at p95. The dense run made 648 requests too, with no failures: 2.73 M input and 31.9 k output tokens, $11.56. Its end-to-end latency was 1.9 s at p50, higher only because the laptop was busier at the time; the Claude step itself took 1.5 s. FiQA is public as well, so the training-data caveat applies.

Run time on the laptop: embedding the corpus took the better part of a day of CPU time, spread over several days because the laptop restarted four times. The embedding cache is saved in 2,048-document shards, so each restart lost only the shard in progress. The last stretch, 14 shards plus the five local runs, took about 5 hours, and the Claude run 16 minutes.

### Bundled sample corpus (smoke test)

`uv run raglab eval configs/sample.yaml`: 30 support articles, 24 queries.

| Run | nDCG@10 | Recall@5 | MRR@10 | Hit@1 | Δ nDCG@10 vs dense [95% CI] | p | p50 latency |
|---|---:|---:|---:|---:|---|---:|---:|
| BM25 | 0.833 | 0.896 | 0.807 | 0.708 | −0.110 [−0.222, −0.007] | 0.06 | 0.2 ms |
| **Dense (bge-small)** | **0.943** | 0.938 | 0.972 | 0.958 | baseline | | 19 ms |
| Hybrid (RRF) | 0.902 | 0.917 | 0.895 | 0.833 | −0.041 [−0.112, +0.011] | 0.26 | 12 ms |
| Dense + cross-encoder@20 | 0.931 | 0.917 | 0.958 | 0.958 | −0.012 [−0.108, +0.063] | 0.82 | 2.5 s |

On 24 easy queries the small dense model is already close to the ceiling, and nothing beats it. BM25 loses on paraphrased questions ("send the bike back" for *returns*, "jet washer" for *pressure washer*), but none of the differences is significant at p < 0.05. This corpus exists to show the pipeline working in a minute, not to rank methods; with 24 queries, one or two queries decide every comparison.

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/piterramon33/rag-retrieval-lab.git
cd rag-retrieval-lab
uv sync --extra bench
```

Search the bundled sample corpus (an e-bike support knowledge base). The first run downloads the two local models, about 150 MB:

```bash
uv run raglab search "my display shows E21 on hills" --mode hybrid --reranker cross-encoder
```

Run the benchmarks:

```bash
uv run raglab eval configs/offline.yaml   # no downloads, hashing embedder + fakes, seconds
uv run raglab eval configs/sample.yaml    # real models on the sample corpus, about a minute
uv run raglab eval configs/scifact.yaml   # downloads BEIR SciFact; ~1 h on a laptop CPU the first time
uv run raglab eval configs/nfcorpus.yaml  # downloads BEIR NFCorpus; longer abstracts, slower to embed
uv run raglab eval configs/fiqa.yaml      # downloads BEIR FiQA; 57k answers, many hours to embed on a laptop
```

Each run writes `results/<name>.json` (every metric, per-query scores, latencies) and `results/<name>.md` (the tables).

In a terminal `eval` shows a progress bar. With output sent to a file (`raglab eval configs/scifact.yaml > run.log`) it writes a line every 10 queries instead, with elapsed time, time remaining and the expected finish time; `--log-every N` changes the interval.

Ask a question with Claude (`ant auth login`, or set `ANTHROPIC_API_KEY`), or offline with the fake provider:

```bash
uv run raglab ask "Can I take the bike on a plane?"
uv run raglab ask "Can I take the bike on a plane?" --provider fake
```

Use it as a library:

```python
from raglab import RetrievalConfig, Retriever
from raglab.datasets import load_dataset

data = load_dataset("data/sample")
retriever = Retriever(data.documents, RetrievalConfig(mode="hybrid", reranker="cross-encoder"))
for hit in retriever.search("chain jumps when I pedal hard", k=3).hits:
    print(hit.doc_id, hit.stage_scores)
```

### Write your own experiment

```yaml
name: my-experiment
dataset: {beir: nfcorpus}          # any BEIR dataset on Hugging Face, or {path: my/dir}
k_values: [1, 5, 10, 100]
primary_metric: ndcg@10
report_metrics: [ndcg@10, recall@100, mrr@10]
baseline: dense
defaults: {embedding_model: BAAI/bge-small-en-v1.5, candidates: 100}
runs:
  - {name: dense, mode: dense}
  - {name: e5, mode: dense, embedding_model: intfloat/multilingual-e5-small}
  - {name: hybrid+ce, mode: hybrid, reranker: cross-encoder, rerank_depth: 50}
  - {name: hybrid+llm, mode: hybrid, reranker: llm, rerank_depth: 20}
```

Bring your own data in the BEIR layout: `corpus.jsonl` (`_id`, `title`, `text`), `queries.jsonl` (`_id`, `text`) and `qrels/test.tsv` (`query-id`, `corpus-id`, `score`, with a header row).

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `fake` (offline, deterministic) |
| `LLM_MODEL` | `claude-opus-5-5` | Model for answers and the `llm` reranker |
| `LLM_EFFORT` | `medium` | `low` … `max` |
| `ANTHROPIC_FALLBACKS` | `default` | Server-side refusal fallbacks; `off` sends plain requests |
| `ANTHROPIC_API_KEY` | | Not needed after `ant auth login` |
| `LLM_CACHE` | `on` | Keep each Claude answer on disk, so a rerun or an interrupted run pays only for new requests; `off` always calls the API |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any fastembed text model, or `hashing` |
| `RERANKER_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Any fastembed cross-encoder |
| `RAGLAB_CACHE_DIR` | `~/.cache/raglab` | Model files, the embedding cache and the Claude answer cache. A large corpus is embedded in shards of 2,048 documents, each saved as it finishes, so an interrupted run resumes from the last finished shard |

Copy `.env.example` to `.env` to set them.

## Tests

```bash
uv run pytest          # 62 tests, offline
uv run ruff check . && uv run ruff format --check .
```

The tests check the metrics against hand-computed cases (graded nDCG, a query with no relevant document retrieved, a relevant document never retrieved). They also cover chunk-to-document deduplication, rerank depth, fusion maths, the significance test, the request sent to the Anthropic API (through a stub client), the experiment runner and the CLI.

## Notes and limits

- The tests reach Claude only through a stub client. The Claude rows (two on each dataset, on dense and on hybrid candidates) are the only benchmarks that call the API: they need credentials and cost $9–12 per full run. A reranker call that fails (a refusal or malformed JSON) keeps the dense order for that query and is counted in the results (`reranker_stats`). An error that stops the run, such as a spending limit, ends it instead of filling the remaining queries with first-stage order. Every answer already received is in the disk cache (`LLM_CACHE`), so rerunning the same command pays only for the queries that are missing; `reranker_stats.cached_responses` says how many came from the cache.
- Latency was measured on a laptop CPU with other work running. Read it as an order of magnitude.
- Exact search is O(N) per query. Beyond a few hundred thousand chunks, put an ANN index behind the same `search` method.

## License

[MIT](LICENSE)
