"""Is run B really better than run A? Paired tests over per-query scores.

Both functions take two equal-length arrays of per-query metric values for the
same queries in the same order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Comparison:
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    wins: int
    losses: int
    ties: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def paired_randomization_test(
    a: np.ndarray, b: np.ndarray, n_resamples: int = 10_000, seed: int = 0
) -> float:
    """Two-sided sign-flip permutation test on the mean of ``b - a``.

    Under the null hypothesis the two systems are exchangeable per query, so
    each difference is equally likely to have either sign.
    """
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    if diff.size == 0 or np.allclose(diff, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    observed = abs(diff.mean())
    signs = rng.choice((-1.0, 1.0), size=(n_resamples, diff.size))
    null = np.abs((signs * diff).mean(axis=1))
    # +1 smoothing: the observed assignment is one of the permutations.
    return float((np.sum(null >= observed - 1e-12) + 1) / (n_resamples + 1))


def bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_resamples: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of ``b - a``."""
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    if diff.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    means = diff[idx].mean(axis=1)
    tail = (1 - level) / 2
    return float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))


def compare(a: np.ndarray, b: np.ndarray, seed: int = 0) -> Comparison:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = b - a
    low, high = bootstrap_ci(a, b, seed=seed)
    return Comparison(
        mean_diff=float(diff.mean()) if diff.size else 0.0,
        ci_low=low,
        ci_high=high,
        p_value=paired_randomization_test(a, b, seed=seed),
        wins=int(np.sum(diff > 1e-12)),
        losses=int(np.sum(diff < -1e-12)),
        ties=int(np.sum(np.abs(diff) <= 1e-12)),
    )
