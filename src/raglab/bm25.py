"""Okapi BM25 over an inverted index, with no third-party dependency."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from raglab.index import top_k

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "such",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """BM25 with the Lucene/BEIR-style IDF ``log(1 + (N - df + 0.5) / (df + 0.5))``."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(self.n_docs, dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            lengths[row] = len(tokens)
            for term, tf in Counter(tokens).items():
                self.postings[term].append((row, tf))
        self.avg_len = float(lengths.mean()) if self.n_docs else 0.0
        # Precompute the length normalisation part of the denominator.
        avg = self.avg_len or 1.0
        self._norm = k1 * (1.0 - b + b * lengths / avg)
        self.idf = {
            term: math.log(1.0 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term, qtf in Counter(tokenize(query)).items():
            postings = self.postings.get(term)
            if not postings:
                continue
            rows = np.fromiter((r for r, _ in postings), dtype=np.int64, count=len(postings))
            tfs = np.fromiter((tf for _, tf in postings), dtype=np.float32, count=len(postings))
            contrib = self.idf[term] * tfs * (self.k1 + 1.0) / (tfs + self._norm[rows])
            scores[rows] += qtf * contrib
        return scores

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.scores(query)
        idx, vals = top_k(scores, k)
        return [(int(i), float(s)) for i, s in zip(idx, vals, strict=True) if s > 0]
