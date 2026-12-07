"""Ranking metrics against graded relevance judgements (qrels).

``qrels`` maps ``doc_id -> grade``; a grade above 0 means relevant. nDCG uses
linear gain (``grade / log2(rank + 1)``), as trec_eval and BEIR do, so nDCG@10
is comparable with published BEIR numbers. Ranked lists must already be
deduplicated per document (the retriever guarantees it).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

Qrels = Mapping[str, int]


def _relevant(qrels: Qrels) -> set[str]:
    return {d for d, g in qrels.items() if g > 0}


def recall_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    rel = _relevant(qrels)
    if not rel:
        return 0.0
    return len(rel.intersection(ranked[:k])) / len(rel)


def precision_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    rel = _relevant(qrels)
    return sum(1 for d in ranked[:k] if d in rel) / k


def hit_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    rel = _relevant(qrels)
    return 1.0 if any(d in rel for d in ranked[:k]) else 0.0


def mrr_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    rel = _relevant(qrels)
    for rank, d in enumerate(ranked[:k], start=1):
        if d in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    dcg = sum(
        qrels.get(d, 0) / math.log2(rank + 1)
        for rank, d in enumerate(ranked[:k], start=1)
        if qrels.get(d, 0) > 0
    )
    ideal = sorted((g for g in qrels.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    rel = _relevant(qrels)
    if not rel:
        return 0.0
    hits, total = 0, 0.0
    for rank, d in enumerate(ranked[:k], start=1):
        if d in rel:
            hits += 1
            total += hits / rank
    return total / min(len(rel), k)


METRICS = {
    "ndcg": ndcg_at_k,
    "recall": recall_at_k,
    "mrr": mrr_at_k,
    "map": average_precision_at_k,
    "precision": precision_at_k,
    "hit": hit_at_k,
}


def score_query(ranked: Sequence[str], qrels: Qrels, k_values: Sequence[int]) -> dict[str, float]:
    """Every metric at every cutoff for one query, keyed like ``ndcg@10``."""
    return {f"{name}@{k}": fn(ranked, qrels, k) for name, fn in METRICS.items() for k in k_values}
