"""Sentence-aware chunking with overlap.

Sizes are measured in words, a close enough proxy for tokens to keep chunks
inside a small embedding model's 512-token window without a tokenizer
dependency. ``chunk_size=0`` keeps every document whole.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from raglab.types import Chunk, Document

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    return [s for s in _SENTENCE_END.split(text) if s]


def chunk_document(doc: Document, chunk_size: int = 0, overlap: int = 0) -> list[Chunk]:
    """Split one document into chunks of about ``chunk_size`` words.

    Sentences are packed greedily; a sentence longer than ``chunk_size`` is
    split on word boundaries. Each new chunk starts with the last ``overlap``
    words of the previous one.
    """
    if chunk_size < 0 or overlap < 0:
        raise ValueError("chunk_size and overlap must be >= 0")
    if chunk_size and overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    full = doc.full_text
    if chunk_size == 0 or len(full.split()) <= chunk_size:
        return [Chunk(chunk_id=f"{doc.doc_id}#0", doc_id=doc.doc_id, text=full, position=0)]

    # Break the text into units no longer than chunk_size words.
    units: list[list[str]] = []
    for sentence in split_sentences(full):
        words = sentence.split()
        for start in range(0, len(words), chunk_size):
            units.append(words[start : start + chunk_size])

    chunks: list[list[str]] = []
    current: list[str] = []
    for unit in units:
        if current and len(current) + len(unit) > chunk_size:
            chunks.append(current)
            current = current[-overlap:] if overlap else []
            # Drop the carried-over tail if it would still overflow.
            if len(current) + len(unit) > chunk_size:
                current = []
        current = current + unit
    if current:
        chunks.append(current)

    return [
        Chunk(chunk_id=f"{doc.doc_id}#{i}", doc_id=doc.doc_id, text=" ".join(words), position=i)
        for i, words in enumerate(chunks)
    ]


def chunk_corpus(docs: Iterable[Document], chunk_size: int = 0, overlap: int = 0) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, chunk_size, overlap))
    return out
