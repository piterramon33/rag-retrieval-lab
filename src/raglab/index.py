"""Exact (brute-force) cosine vector index on a numpy matrix.

Exact search is the right baseline for evaluation: recall numbers then reflect
the embedding model, not approximate-nearest-neighbour error. A single matrix
product over 100k x 384 float32 vectors takes a few milliseconds on a CPU.
Swap in an ANN index (HNSW, IVF) behind the same two methods when the corpus
outgrows that.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from raglab.embeddings import l2_normalize


def top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Indices and scores of the ``k`` largest values, best first."""
    k = min(k, scores.shape[0])
    if k <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return idx, scores[idx]


class VectorIndex:
    def __init__(self, vectors: np.ndarray, ids: list[str]) -> None:
        if vectors.shape[0] != len(ids):
            raise ValueError(f"{vectors.shape[0]} vectors but {len(ids)} ids")
        self.vectors = l2_normalize(vectors) if len(ids) else vectors.astype(np.float32)
        self.ids = list(ids)

    def __len__(self) -> int:
        return len(self.ids)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return ``(row, cosine)`` pairs for the ``k`` nearest rows."""
        if not self.ids:
            return []
        q = l2_normalize(query_vector)[0]
        idx, scores = top_k(self.vectors @ q, k)
        return [(int(i), float(s)) for i, s in zip(idx, scores, strict=True)]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, vectors=self.vectors, ids=np.array(self.ids, dtype=object))

    @classmethod
    def load(cls, path: Path) -> VectorIndex:
        data = np.load(path, allow_pickle=True)
        return cls(data["vectors"], [str(i) for i in data["ids"]])
