from itertools import pairwise

import numpy as np
import pytest

from raglab.bm25 import BM25Index, tokenize
from raglab.chunking import chunk_document, split_sentences
from raglab.embeddings import HashingEmbedder, embed_corpus_cached, get_embedder
from raglab.fusion import reciprocal_rank_fusion, weighted_score_fusion
from raglab.index import VectorIndex, top_k
from raglab.stats import compare, paired_randomization_test
from raglab.types import Document

# --- chunking ---------------------------------------------------------------


def test_short_document_is_one_chunk():
    doc = Document("x", "One sentence. Two sentences.", title="T")
    chunks = chunk_document(doc, chunk_size=50)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("T\n")
    assert chunks[0].chunk_id == "x#0"


def test_chunks_respect_size_and_overlap():
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(20)]
    doc = Document("x", " ".join(sentences))
    chunks = chunk_document(doc, chunk_size=30, overlap=7)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 30 for c in chunks)
    assert {c.doc_id for c in chunks} == {"x"}
    # each chunk after the first starts with the previous chunk's last 7 words
    for prev, cur in pairwise(chunks):
        assert cur.text.split()[:7] == prev.text.split()[-7:]


def test_long_sentence_is_split_on_words():
    doc = Document("x", " ".join(["word"] * 95) + ".")
    chunks = chunk_document(doc, chunk_size=40)
    assert [len(c.text.split()) for c in chunks] == [40, 40, 15]


def test_chunking_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_document(Document("x", "a b c"), chunk_size=10, overlap=10)


def test_split_sentences():
    assert split_sentences("Hi there. E21 shows up! Why? ok") == [
        "Hi there.",
        "E21 shows up!",
        "Why? ok",
    ]


# --- embeddings & index -----------------------------------------------------


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder(dim=64)
    a = emb.embed_documents(["the motor overheats", "charge the battery"])
    b = emb.embed_documents(["the motor overheats", "charge the battery"])
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    q = emb.embed_queries(["motor overheats"])
    assert int(np.argmax(a @ q[0])) == 0


def test_get_embedder_names():
    assert get_embedder("hashing").name == "hashing-512"
    assert get_embedder("hashing-32").name == "hashing-32"
    assert (
        get_embedder("BAAI/bge-small-en-v1.5").name == "BAAI/bge-small-en-v1.5"
    )  # lazy, no download


def test_embedding_cache_round_trip(tmp_path):
    calls = []

    class Counting(HashingEmbedder):
        def embed_documents(self, texts):
            calls.append(len(texts))
            return super().embed_documents(texts)

    emb = Counting(dim=16)
    first = embed_corpus_cached(emb, ["a b", "c d"], cache_dir=tmp_path)
    second = embed_corpus_cached(emb, ["a b", "c d"], cache_dir=tmp_path)
    assert np.array_equal(first, second)
    assert calls == [2]
    embed_corpus_cached(emb, ["a b", "changed"], cache_dir=tmp_path)
    assert calls == [2, 2]


def test_sharded_embedding_matches_one_pass_and_cleans_up(tmp_path):
    emb = HashingEmbedder(dim=16)
    texts = [f"doc {i} word{i % 3}" for i in range(10)]
    sharded = embed_corpus_cached(emb, texts, cache_dir=tmp_path, shard_size=4)
    assert np.array_equal(sharded, emb.embed_documents(texts))
    # Same single cache file as an unsharded run, and no shard folder left behind.
    assert [p.suffix for p in tmp_path.iterdir()] == [".npy"]
    again = embed_corpus_cached(emb, texts, cache_dir=tmp_path, shard_size=4)
    assert np.array_equal(again, sharded)


def test_sharded_embedding_resumes_after_a_crash(tmp_path):
    calls: list[int] = []

    class CrashOnSecondShard(HashingEmbedder):
        crash = True

        def embed_documents(self, texts):
            calls.append(len(texts))
            if self.crash and len(calls) == 2:
                raise KeyboardInterrupt  # stands in for a crash or a shutdown
            return super().embed_documents(texts)

    emb = CrashOnSecondShard(dim=16)
    texts = [f"doc {i}" for i in range(10)]
    with pytest.raises(KeyboardInterrupt):
        embed_corpus_cached(emb, texts, cache_dir=tmp_path, shard_size=4)
    assert calls == [4, 4]

    emb.crash = False
    # A shard cut off mid-write is unreadable; it is encoded again, not trusted.
    (parts,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    (parts / "00001.npy").write_bytes(b"truncated")
    result = embed_corpus_cached(emb, texts, cache_dir=tmp_path, shard_size=4)
    assert calls == [4, 4, 4, 2]  # the first shard came from disk
    assert np.array_equal(result, HashingEmbedder(dim=16).embed_documents(texts))


def test_top_k_and_vector_index(tmp_path):
    idx, vals = top_k(np.array([0.1, 0.9, 0.5, 0.7]), 2)
    assert idx.tolist() == [1, 3]
    assert vals.tolist() == pytest.approx([0.9, 0.7])

    vectors = np.eye(3, dtype=np.float32)
    index = VectorIndex(vectors, ["x", "y", "z"])
    assert index.search(np.array([0.0, 1.0, 0.1]), 2)[0][0] == 1
    index.save(tmp_path / "idx.npz")
    loaded = VectorIndex.load(tmp_path / "idx.npz")
    assert loaded.ids == ["x", "y", "z"]


# --- bm25 -------------------------------------------------------------------


def test_bm25_ranks_exact_term_match_first():
    texts = [
        "the battery charges overnight",
        "error code E21 motor overheating",
        "error code E07 battery communication",
    ]
    bm = BM25Index(texts)
    results = bm.search("E21 error", 3)
    assert results[0][0] == 1
    assert bm.search("nonexistent term", 3) == []
    assert "the" not in tokenize("the motor")


def test_bm25_rare_terms_weigh_more():
    bm = BM25Index(["common common rare", "common common common", "common"])
    scores = bm.scores("rare common")
    assert scores[0] > scores[1] > 0


# --- fusion -----------------------------------------------------------------


def test_rrf_rewards_agreement():
    dense = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    sparse = [("b", 12.0), ("d", 9.0), ("a", 3.0)]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    assert [k for k, _ in fused][:2] == ["b", "a"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_weighted_fusion_alpha_extremes():
    dense = [("a", 0.9), ("b", 0.1)]
    sparse = [("b", 10.0), ("a", 1.0)]
    assert weighted_score_fusion(dense, sparse, alpha=1.0)[0][0] == "a"
    assert weighted_score_fusion(dense, sparse, alpha=0.0)[0][0] == "b"
    with pytest.raises(ValueError):
        weighted_score_fusion(dense, sparse, alpha=1.5)


# --- stats ------------------------------------------------------------------


def test_randomization_test_detects_consistent_gain():
    rng = np.random.default_rng(1)
    a = rng.uniform(0.2, 0.6, 200)
    b = a + 0.05
    assert paired_randomization_test(a, b) < 0.001
    c = compare(a, b)
    assert c.significant and c.wins == 200 and c.ci_low > 0


def test_randomization_test_identical_runs():
    a = np.array([0.1, 0.5, 0.9])
    assert paired_randomization_test(a, a) == 1.0
    c = compare(a, a)
    assert not c.significant and c.ties == 3


def test_randomization_test_symmetric_changes_are_not_significant():
    a = np.linspace(0.2, 0.8, 100)
    b = a + np.tile([0.1, -0.1], 50)  # as many gains as losses, mean difference 0
    assert paired_randomization_test(a, b) > 0.5
    c = compare(a, b)
    assert c.wins == c.losses == 50
    assert c.ci_low < 0 < c.ci_high
