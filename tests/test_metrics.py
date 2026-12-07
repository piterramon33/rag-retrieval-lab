import math

import pytest

from raglab.metrics import (
    average_precision_at_k,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    score_query,
)

RANKED = ["a", "b", "c", "d"]
QRELS = {
    "b": 2,
    "d": 1,
    "e": 1,
    "z": 0,
}  # e is relevant but never retrieved; z is judged irrelevant


def test_recall_counts_unretrieved_relevant_docs():
    assert recall_at_k(RANKED, QRELS, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, QRELS, 4) == pytest.approx(2 / 3)


def test_precision_hit_mrr():
    assert precision_at_k(RANKED, QRELS, 4) == pytest.approx(0.5)
    assert precision_at_k(RANKED, QRELS, 1) == 0.0
    assert hit_at_k(RANKED, QRELS, 1) == 0.0
    assert hit_at_k(RANKED, QRELS, 2) == 1.0
    assert mrr_at_k(RANKED, QRELS, 4) == pytest.approx(0.5)
    assert mrr_at_k(RANKED, QRELS, 1) == 0.0


def test_ndcg_graded_linear_gain_hand_computed():
    dcg = 2 / math.log2(3) + 1 / math.log2(5)
    idcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, QRELS, 4) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(RANKED, QRELS, 4) == pytest.approx(0.540586, abs=1e-6)


def test_ndcg_ideal_is_cut_at_k():
    # With k=1 the ideal list is just the grade-2 doc.
    assert ndcg_at_k(["b"], QRELS, 1) == pytest.approx(1.0)
    assert ndcg_at_k(["d"], QRELS, 1) == pytest.approx(0.5)


def test_average_precision():
    # hits at rank 2 (P=1/2) and rank 4 (P=2/4), normalised by min(|rel|=3, k=4)
    assert average_precision_at_k(RANKED, QRELS, 4) == pytest.approx(1 / 3)


def test_no_relevant_doc_retrieved_scores_zero():
    scores = score_query(["x", "y"], {"a": 1}, [1, 10])
    assert all(v == 0.0 for v in scores.values())


def test_perfect_ranking_scores_one():
    scores = score_query(["b", "d", "e"], QRELS, [3])
    for name in ("ndcg@3", "recall@3", "mrr@3", "map@3", "hit@3"):
        assert scores[name] == pytest.approx(1.0), name


def test_query_without_relevant_docs_does_not_divide_by_zero():
    assert recall_at_k(RANKED, {"a": 0}, 4) == 0.0
    assert ndcg_at_k(RANKED, {}, 4) == 0.0
    assert average_precision_at_k(RANKED, {}, 4) == 0.0
