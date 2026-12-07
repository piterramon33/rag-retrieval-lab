"""Core data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Document:
    """A source document. Relevance judgements (qrels) refer to ``doc_id``."""

    doc_id: str
    text: str
    title: str = ""

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.text}".strip() if self.title else self.text


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable passage cut from a document."""

    chunk_id: str
    doc_id: str
    text: str
    position: int = 0


@dataclass(slots=True)
class Hit:
    """One document in a ranked result list.

    Retrieval runs over chunks, but results are reported per document: ``chunk``
    is the document's best-scoring passage. ``stage_scores`` keeps the score from
    every stage (``dense``, ``bm25``, ``fused``, ``rerank``) for inspection.
    """

    doc_id: str
    chunk: Chunk
    score: float
    stage_scores: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class SearchResult:
    query: str
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def doc_ids(self) -> list[str]:
        return [h.doc_id for h in self.hits]
