"""Merge ranked lists from several retrievers.

Each input is a list of ``(key, score)`` pairs, best first.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

Ranked = Sequence[tuple[Hashable, float]]


def reciprocal_rank_fusion(
    rankings: Sequence[Ranked], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[Hashable, float]]:
    """RRF (Cormack et al., 2009): ``score = sum_i w_i / (k + rank_i)``, ranks from 1.

    Uses ranks only, so it needs no score calibration between retrievers.
    """
    weights = weights or [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("one weight per ranking")
    fused: dict[Hashable, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, (key, _) in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


def _min_max(ranking: Ranked) -> dict[Hashable, float]:
    if not ranking:
        return {}
    values = [s for _, s in ranking]
    lo, hi = min(values), max(values)
    span = hi - lo
    return {key: (s - lo) / span if span > 0 else 1.0 for key, s in ranking}


def weighted_score_fusion(
    dense: Ranked, sparse: Ranked, alpha: float = 0.5
) -> list[tuple[Hashable, float]]:
    """Convex combination of min-max normalised scores: ``alpha*dense + (1-alpha)*sparse``.

    A key missing from one list gets 0 for that list.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    d, s = _min_max(dense), _min_max(sparse)
    keys = list(dict.fromkeys([*d, *s]))
    fused = {key: alpha * d.get(key, 0.0) + (1 - alpha) * s.get(key, 0.0) for key in keys}
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
