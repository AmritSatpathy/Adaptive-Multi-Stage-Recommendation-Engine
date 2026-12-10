"""Ranking metrics for binary relevance."""

from math import fsum, log2
from typing import NamedTuple

from readams.retrieval.baselines import ItemIds


class RankingMetrics(NamedTuple):
    recall: float
    ndcg: float


def binary_rank_metrics(
    recommended: ItemIds, relevant: set[int], k: int
) -> RankingMetrics:
    """Score a distinct ranked list against a nonempty set of eligible relevant IDs."""
    if k <= 0 or not relevant:
        raise ValueError(
            "Ranking metrics require positive k and at least one relevant item"
        )
    hits = [
        rank for rank, item in enumerate(recommended[:k], start=1) if item in relevant
    ]
    dcg = fsum(1 / log2(rank + 1) for rank in hits)
    ideal = fsum(1 / log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return RankingMetrics(len(hits) / len(relevant), dcg / ideal)
