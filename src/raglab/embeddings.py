"""Text embedders.

* ``FastEmbedEmbedder`` runs ONNX models locally (default ``BAAI/bge-small-en-v1.5``).
  No API key, nothing leaves the machine.
* ``HashingEmbedder`` is a deterministic feature-hashing embedder for tests and
  offline demos. It captures word overlap only, so treat its scores as a
  lexical sanity baseline, not a semantic model.

Every embedder returns L2-normalised float32 rows, so a dot product is cosine
similarity. Queries and documents go through separate methods because many
retrieval models (BGE, E5, Nomic) encode them with different prefixes.
"""

from __future__ import annotations

import hashlib
import re
from itertools import pairwise
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from raglab.settings import get_settings

_TOKEN = re.compile(r"[a-z0-9]+")


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


@runtime_checkable
class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic bag of unigrams + bigrams hashed into ``dim`` buckets."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        tokens = _TOKEN.findall(text.lower())
        features = tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat in features:
            digest = hashlib.blake2b(feat.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[bucket] += sign
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vector(t) for t in texts]))

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embed_documents(texts)


class FastEmbedEmbedder:
    """Local ONNX embedding model through fastembed. The model loads on first use."""

    def __init__(self, model_name: str, batch_size: int = 64, cache_dir: Path | None = None):
        self.name = model_name
        self.batch_size = batch_size
        self._cache_dir = cache_dir or get_settings().model_cache_dir
        self._model = None

    @property
    def model(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            from fastembed import TextEmbedding

            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(model_name=self.name, cache_dir=str(self._cache_dir))
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return l2_normalize(np.array(list(self.model.embed(texts, batch_size=self.batch_size))))

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return l2_normalize(np.array(list(self.model.query_embed(texts))))


def get_embedder(name: str) -> Embedder:
    """``hashing`` or ``hashing-<dim>`` for the fake; anything else is a fastembed model id."""
    if name == "hashing":
        return HashingEmbedder()
    if name.startswith("hashing-"):
        return HashingEmbedder(dim=int(name.split("-", 1)[1]))
    return FastEmbedEmbedder(name)


def embed_corpus_cached(
    embedder: Embedder, texts: list[str], cache_dir: Path | None = None
) -> np.ndarray:
    """Embed documents, caching the matrix on disk keyed by model and exact texts.

    Benchmarks re-run many configurations over the same corpus; the cache makes
    every run after the first one skip document encoding.
    """
    if cache_dir is None:
        cache_dir = get_settings().embedding_cache_dir
    digest = hashlib.sha256(embedder.name.encode())
    for text in texts:
        digest.update(text.encode("utf-8", "replace"))
        digest.update(b"\x00")
    path = cache_dir / f"{digest.hexdigest()[:32]}.npy"
    if path.is_file():
        cached = np.load(path)
        if cached.shape[0] == len(texts):
            return cached
    matrix = embedder.embed_documents(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
    return matrix
