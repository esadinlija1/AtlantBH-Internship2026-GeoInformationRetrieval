"""Unit tests of geoir.eval.metrics."""
import math

import pytest

from geoir.eval.metrics import hit_at_k, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k, with_merged_ids

RANKED = [5, 1, 7, 2, 9]          # relevant: 1 and 2 at ranks 2 and 4
RELEVANT = {1, 2, 3}


def test_hit():
    assert hit_at_k(RANKED, RELEVANT, 1) == 0.0
    assert hit_at_k(RANKED, RELEVANT, 2) == 1.0


def test_precision_divides_by_k():
    assert precision_at_k(RANKED, RELEVANT, 5) == pytest.approx(2 / 5)
    assert precision_at_k(RANKED[:2], RELEVANT, 10) == pytest.approx(1 / 10)


def test_recall():
    assert recall_at_k(RANKED, RELEVANT, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, RELEVANT, 5) == pytest.approx(2 / 3)


def test_mrr():
    assert mrr_at_k(RANKED, RELEVANT, 5) == 0.5
    assert mrr_at_k(RANKED, RELEVANT, 1) == 0.0


def test_ndcg():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, RELEVANT, 5) == pytest.approx(dcg / idcg)
    assert ndcg_at_k([1, 2, 3], RELEVANT, 3) == pytest.approx(1.0)
    assert ndcg_at_k([1], {1}, 10) == pytest.approx(1.0)     # ideal list has only len(relevant) hits


def test_merged_ids_count_as_hit():
    ranked = with_merged_ids([5, 8], [[], [100, 101]])
    assert ranked == [(5,), (8, 100, 101)]
    assert hit_at_k(ranked, {101}, 2) == 1.0 and mrr_at_k(ranked, {101}, 2) == 0.5
    # one merged POI covers two relevant ids: one relevant result, full recall
    assert precision_at_k(ranked, {100, 101}, 2) == 0.5
    assert recall_at_k(ranked, {100, 101}, 2) == 1.0


def test_string_ids_are_not_split_into_characters():
    assert hit_at_k(["node/12"], {"node/12"}, 1) == 1.0


def test_empty_cases_and_bad_k():
    assert recall_at_k([1], set(), 5) == ndcg_at_k([1], set(), 5) == hit_at_k([1], set(), 5) == 0.0
    assert mrr_at_k([], {1}, 5) == 0.0
    with pytest.raises(ValueError):
        hit_at_k([1], {1}, 0)
    with pytest.raises(ValueError):
        with_merged_ids([1, 2], [[]])
