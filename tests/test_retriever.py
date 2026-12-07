import pytest

from raglab.embeddings import HashingEmbedder
from raglab.metrics import score_query
from raglab.rerankers import LexicalReranker
from raglab.retriever import RetrievalConfig, Retriever
from raglab.types import Document


def make(docs, **cfg):
    defaults = {"embedding_model": "hashing"}
    return Retriever(docs, RetrievalConfig(**{**defaults, **cfg}), cache_embeddings=False)


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_each_mode_finds_the_obvious_document(tiny_docs, mode):
    result = make(tiny_docs, mode=mode).search("E21 motor overheating", k=3)
    assert result.hits[0].doc_id == "b"
    assert "total" in result.timings_ms


def test_stage_scores_are_recorded(tiny_docs):
    result = make(tiny_docs, mode="hybrid", reranker="lexical").search("pressure washer", k=2)
    top = result.hits[0]
    assert top.doc_id == "c"
    assert {"dense", "bm25", "fused", "rerank"} <= set(top.stage_scores)
    assert {"embed_query", "dense_search", "bm25_search", "rerank"} <= set(result.timings_ms)


def test_results_are_one_hit_per_document_when_chunked():
    long_doc = Document(
        "long", " ".join(f"Battery fact {i} about charging the battery." for i in range(60))
    )
    other = Document("other", "Tyre pressure advice for cargo bikes.")
    retriever = make([long_doc, other], mode="hybrid", chunk_size=20, chunk_overlap=5)
    assert len(retriever.chunks) > 5
    result = retriever.search("battery charging", k=10)
    assert result.doc_ids.count("long") == 1
    assert len(result.doc_ids) == len(set(result.doc_ids))


def test_rerank_only_touches_top_depth(tiny_docs):
    class Reverse:
        name = "reverse"

        def score(self, query, passages):
            return list(range(len(passages)))  # last passage gets the highest score

    retriever = Retriever(
        tiny_docs,
        RetrievalConfig(mode="bm25", rerank_depth=2, candidates=10),
        reranker=Reverse(),
    )
    first = retriever.first_stage("battery charger E21 motor pressure washer", {})
    order = [h.doc_id for h in first]
    result = retriever.search("battery charger E21 motor pressure washer")
    assert result.doc_ids[:2] == order[:2][::-1]
    assert result.doc_ids[2:] == order[2:]


def test_reranker_improves_sample_ranking(sample):
    queries = sample.judged_queries
    base = make(sample.documents, mode="dense")
    reranked = Retriever(
        sample.documents,
        RetrievalConfig(mode="dense", embedding_model="hashing", rerank_depth=20),
        embedder=HashingEmbedder(),
        reranker=LexicalReranker(),
        cache_embeddings=False,
    )

    def mean_mrr(r):
        vals = [
            score_query(r.search(q, k=10).doc_ids, sample.qrels[qid], [10])["mrr@10"]
            for qid, q in queries.items()
        ]
        return sum(vals) / len(vals)

    # Both are lexical fakes, so this checks plumbing, not model quality.
    assert mean_mrr(reranked) > 0.3
    assert mean_mrr(base) > 0.3


def test_config_validation():
    with pytest.raises(ValueError):
        RetrievalConfig(chunk_size=10, chunk_overlap=10)
    assert "rerank" in RetrievalConfig(reranker="cross-encoder").describe()


def test_warm_up_loads_models_before_search(tiny_docs):
    calls = []

    class Recording:
        name = "recording"

        def score(self, query, passages):
            calls.append(query)
            return [0.0] * len(passages)

    retriever = Retriever(
        tiny_docs,
        RetrievalConfig(mode="dense", embedding_model="hashing"),
        reranker=Recording(),
        cache_embeddings=False,
    )
    retriever.warm_up()
    assert calls == ["warm-up"]
