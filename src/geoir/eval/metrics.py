"""Ranking metrics with binary relevance; pure functions, no files or models.

`retrieved_ids` is a ranked list in which each result is either one id or a collection of ids: the POI's own id
followed by its `merged_ids` from `geoir.data.dedup`. A result is relevant if any of its ids is in
`relevant_ids`, so a query labelled with the id of a duplicate that dedup merged away still finds the merged POI.
`with_merged_ids` builds that form from parallel lists.

    >>> ranked = with_merged_ids([10, 20, 30], [[], [21, 22], []])
    >>> hit_at_k(ranked, {22}, 1), hit_at_k(ranked, {22}, 2), mrr_at_k(ranked, {22}, 10)
    (0.0, 1.0, 0.5)
"""
from __future__ import annotations

import math
from typing import Callable, Collection, Hashable, Iterable, Sequence

Result = Hashable | Collection[Hashable]


def with_merged_ids(ids: Sequence[Hashable], merged_ids: Sequence[Iterable[Hashable] | None]) -> list[tuple]:
    """Pair each retrieved id with its merged ids: [(id, *merged), ...]."""
    if len(ids) != len(merged_ids):
        raise ValueError("ids and merged_ids must have the same length")
    return [(i, *(m if m is not None else ())) for i, m in zip(ids, merged_ids)]


def _ids_of(result: Result) -> frozenset:
    if isinstance(result, (str, bytes)) or not isinstance(result, Collection):
        return frozenset((result,))
    return frozenset(result)


def _check(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")


def _relevance(retrieved_ids: Sequence[Result], relevant: frozenset, k: int) -> list[int]:
    """1/0 for each of the top k results."""
    return [int(bool(_ids_of(r) & relevant)) for r in list(retrieved_ids)[:k]]


def hit_at_k(retrieved_ids: Sequence[Result], relevant_ids: Iterable[Hashable], k: int) -> float:
    """1.0 if any of the top k results is relevant."""
    _check(k)
    return float(any(_relevance(retrieved_ids, frozenset(relevant_ids), k)))


def precision_at_k(retrieved_ids: Sequence[Result], relevant_ids: Iterable[Hashable], k: int) -> float:
    """Relevant results among the top k, divided by k (a list shorter than k counts the gap as misses)."""
    _check(k)
    return sum(_relevance(retrieved_ids, frozenset(relevant_ids), k)) / k


def recall_at_k(retrieved_ids: Sequence[Result], relevant_ids: Iterable[Hashable], k: int) -> float:
    """Share of the relevant ids covered by the top k results (one merged POI can cover several)."""
    _check(k)
    relevant = frozenset(relevant_ids)
    if not relevant:
        return 0.0
    found = set()
    for r in list(retrieved_ids)[:k]:
        found |= _ids_of(r) & relevant
    return len(found) / len(relevant)


def mrr_at_k(retrieved_ids: Sequence[Result], relevant_ids: Iterable[Hashable], k: int) -> float:
    """1 / rank of the first relevant result in the top k, else 0 (the reciprocal rank of one query)."""
    _check(k)
    for rank, rel in enumerate(_relevance(retrieved_ids, frozenset(relevant_ids), k), start=1):
        if rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[Result], relevant_ids: Iterable[Hashable], k: int) -> float:
    """Binary NDCG: sum of 1 / log2(rank + 1) over relevant results, over the same sum for an ideal list that
    has min(k, len(relevant_ids)) relevant results first."""
    _check(k)
    relevant = frozenset(relevant_ids)
    if not relevant:
        return 0.0
    dcg = sum(rel / math.log2(rank + 1)
              for rank, rel in enumerate(_relevance(retrieved_ids, relevant, k), start=1))
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / idcg


# name prefix -> metric; reports use names like "NDCG@10"
METRICS: dict[str, Callable[[Sequence[Result], Iterable[Hashable], int], float]] = {
    "Hit": hit_at_k, "P": precision_at_k, "Recall": recall_at_k, "MRR": mrr_at_k, "NDCG": ndcg_at_k,
}
