"""rag-retrieval-lab: RAG with local embeddings, hybrid search, reranking and evaluation."""

from raglab.generation import Answer, RAGPipeline
from raglab.retriever import RetrievalConfig, Retriever
from raglab.types import Chunk, Document, Hit, SearchResult

__all__ = [
    "Answer",
    "Chunk",
    "Document",
    "Hit",
    "RAGPipeline",
    "RetrievalConfig",
    "Retriever",
    "SearchResult",
]
__version__ = "0.1.0"
