"""The retrieval pipeline: first stage (dense, BM25 or hybrid) -> per-document dedup -> rerank.

::

    query ─┬─ embed ─ vector index ─┐
           │                        ├─ fuse (RRF | weighted) ─ best chunk per doc ─┐
           └─ BM25 ─────────────────┘                                              │
                                                    hits ─ rerank top N ───────────┘

Retrieval runs over chunks; results are documents. A document's position is
that of its best chunk, so a long document split into many chunks cannot fill
the result list on its own, and metrics computed against document-level qrels
stay correct.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from raglab.bm25 import BM25Index
from raglab.chunking import chunk_corpus
from raglab.embeddings import Embedder, embed_corpus_cached, get_embedder
from raglab.fusion import reciprocal_rank_fusion, weighted_score_fusion
from raglab.index import VectorIndex
from raglab.rerankers import Reranker, get_reranker
from raglab.types import Chunk, Document, Hit, SearchResult


class RetrievalConfig(BaseModel):
    """Everything that defines one retrieval setup. Experiments vary these fields."""

    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(60, ge=1)
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="dense weight for weighted fusion")
    chunk_size: int = Field(0, ge=0, description="words per chunk; 0 keeps documents whole")
    chunk_overlap: int = Field(0, ge=0)
    candidates: int = Field(100, ge=1, description="documents kept after the first stage")
    reranker: str = "none"
    rerank_depth: int = Field(50, ge=1, description="how many first-stage documents to rerank")

    @model_validator(mode="after")
    def _check(self) -> RetrievalConfig:
        if self.chunk_size and self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    def describe(self) -> str:
        parts = [self.mode]
        if self.mode != "bm25":
            parts.append(self.embedding_model.split("/")[-1])
        if self.mode == "hybrid":
            parts.append("rrf" if self.fusion == "rrf" else f"weighted a={self.alpha}")
        if self.chunk_size:
            parts.append(f"chunks {self.chunk_size}/{self.chunk_overlap}")
        if self.reranker != "none":
            parts.append(f"rerank {self.reranker.split('/')[-1]}@{self.rerank_depth}")
        return " · ".join(parts)


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class Retriever:
    def __init__(
        self,
        documents: Sequence[Document],
        config: RetrievalConfig | None = None,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        cache_embeddings: bool = True,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.documents = {d.doc_id: d for d in documents}
        self.chunks: list[Chunk] = chunk_corpus(
            documents, self.config.chunk_size, self.config.chunk_overlap
        )
        self.reranker = reranker if reranker is not None else get_reranker(self.config.reranker)
        self.embedder: Embedder | None = None
        self.vector_index: VectorIndex | None = None
        self.bm25: BM25Index | None = None
        self.build_timings_ms: dict[str, float] = {}

        texts = [c.text for c in self.chunks]
        if self.config.mode in ("dense", "hybrid"):
            self.embedder = embedder or get_embedder(self.config.embedding_model)
            start = time.perf_counter()
            vectors = (
                embed_corpus_cached(self.embedder, texts)
                if cache_embeddings
                else self.embedder.embed_documents(texts)
            )
            self.vector_index = VectorIndex(vectors, [c.chunk_id for c in self.chunks])
            self.build_timings_ms["embed_corpus"] = _ms(start)
        if self.config.mode in ("bm25", "hybrid"):
            start = time.perf_counter()
            self.bm25 = BM25Index(texts)
            self.build_timings_ms["bm25_index"] = _ms(start)

    @property
    def _chunk_pool(self) -> int:
        """How many chunks to pull so that dedup still leaves ``candidates`` documents."""
        per_doc = len(self.chunks) / max(len(self.documents), 1)
        return max(self.config.candidates, int(self.config.candidates * min(per_doc, 8.0) + 0.5))

    def first_stage(self, query: str, timings: dict[str, float]) -> list[Hit]:
        cfg = self.config
        pool = self._chunk_pool
        dense: list[tuple[int, float]] = []
        sparse: list[tuple[int, float]] = []

        if self.vector_index is not None and self.embedder is not None:
            start = time.perf_counter()
            q_vec = self.embedder.embed_queries([query])
            timings["embed_query"] = _ms(start)
            start = time.perf_counter()
            dense = self.vector_index.search(q_vec, pool)
            timings["dense_search"] = _ms(start)
        if self.bm25 is not None:
            start = time.perf_counter()
            sparse = self.bm25.search(query, pool)
            timings["bm25_search"] = _ms(start)

        start = time.perf_counter()
        if cfg.mode == "dense":
            ranked = dense
        elif cfg.mode == "bm25":
            ranked = sparse
        elif cfg.fusion == "rrf":
            ranked = reciprocal_rank_fusion([dense, sparse], k=cfg.rrf_k)  # type: ignore[assignment]
        else:
            ranked = weighted_score_fusion(dense, sparse, alpha=cfg.alpha)  # type: ignore[assignment]

        dense_scores = dict(dense)
        sparse_scores = dict(sparse)
        hits: list[Hit] = []
        seen: set[str] = set()
        for row, score in ranked:
            chunk = self.chunks[int(row)]
            if chunk.doc_id in seen:
                continue
            seen.add(chunk.doc_id)
            stage: dict[str, float] = {}
            if row in dense_scores:
                stage["dense"] = dense_scores[row]
            if row in sparse_scores:
                stage["bm25"] = sparse_scores[row]
            if cfg.mode == "hybrid":
                stage["fused"] = float(score)
            hits.append(
                Hit(doc_id=chunk.doc_id, chunk=chunk, score=float(score), stage_scores=stage)
            )
            if len(hits) >= cfg.candidates:
                break
        timings["fuse_dedup"] = _ms(start)
        return hits

    def rerank(self, query: str, hits: list[Hit], timings: dict[str, float]) -> list[Hit]:
        if self.reranker is None or not hits:
            return hits
        start = time.perf_counter()
        head, tail = hits[: self.config.rerank_depth], hits[self.config.rerank_depth :]
        scores = self.reranker.score(query, [h.chunk.text for h in head])
        for hit, score in zip(head, scores, strict=True):
            hit.stage_scores["rerank"] = score
            hit.score = score
        # Stable sort keeps first-stage order between equal rerank scores.
        head = sorted(head, key=lambda h: h.score, reverse=True)
        timings["rerank"] = _ms(start)
        return head + tail

    def warm_up(self) -> None:
        """Load lazily initialised models now, so the first search's timings are search only."""
        if self.embedder is not None:
            self.embedder.embed_queries(["warm-up"])
        if self.reranker is not None and not getattr(self.reranker, "name", "").startswith("llm"):
            self.reranker.score("warm-up", ["warm-up"])

    def search(self, query: str, k: int | None = None) -> SearchResult:
        timings: dict[str, float] = {}
        start = time.perf_counter()
        hits = self.rerank(query, self.first_stage(query, timings), timings)
        timings["total"] = _ms(start)
        return SearchResult(query=query, hits=hits[:k] if k else hits, timings_ms=timings)
