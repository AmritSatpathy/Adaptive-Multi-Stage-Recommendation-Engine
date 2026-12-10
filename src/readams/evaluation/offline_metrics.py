"""Metrics and paired resampling for the offline study."""

from math import isfinite
from typing import NamedTuple

import numpy as np

from readams.retrieval.baselines import ItemIds, Scores

from .metrics import binary_rank_metrics


class ListQuality(NamedTuple):
    recall: float
    ndcg: float
    precision: float
    reciprocal_rank: float
    hit_rate: float


def list_quality(ids: ItemIds, relevant: set[int], k: int) -> ListQuality:
    """Binary quality over known positives, with precision defined over k slots."""
    returned = ids[:k]
    if len(np.unique(returned)) != len(returned):
        raise ValueError("Quality metrics require distinct recommended IDs")
    recall, ndcg = binary_rank_metrics(returned, relevant, k)
    hits = [i for i, item in enumerate(returned, 1) if item in relevant]
    return ListQuality(
        recall, ndcg, len(hits) / k, 1 / hits[0] if hits else 0.0, float(bool(hits))
    )


def paired_user_interval(
    users: ItemIds, left: Scores, right: Scores, draws: int, rng: np.random.Generator
) -> list[float] | None:
    """Cluster bootstrap a query-weighted mean difference, retaining all user windows."""
    _, groups, sizes = np.unique(users, return_inverse=True, return_counts=True)
    if len(sizes) < 2:
        return None
    sums = np.bincount(groups, weights=left - right)
    means = []
    for start in range(0, draws, 128):
        sample = rng.integers(len(sizes), size=(min(draws - start, 128), len(sizes)))
        means.extend(sums[sample].sum(axis=1) / sizes[sample].sum(axis=1))
    return np.percentile(means, (2.5, 97.5)).tolist()


def paired_p95_interval(
    trials: ItemIds, left: Scores, right: Scores, draws: int, rng: np.random.Generator
) -> list[float] | None:
    """Resample entire paired trials when comparing serial latency distributions."""
    groups = [np.flatnonzero(trials == trial) for trial in np.unique(trials)]
    if len(groups) < 2:
        return None
    samples = rng.integers(len(groups), size=(draws, len(groups)))
    keys, counts = np.unique(np.sort(samples, axis=1), axis=0, return_counts=True)
    differences = []
    for key, count in zip(keys, counts, strict=True):
        chosen = np.concatenate([groups[i] for i in key])
        delta = float(
            np.percentile(left[chosen], 95) - np.percentile(right[chosen], 95)
        )
        differences.extend([delta] * count)
    return np.percentile(differences, (2.5, 97.5)).tolist()


def pareto_frontier(points: dict[str, tuple[float, float]]) -> list[str]:
    """Return nondominated names for (latency, quality), with ties kept."""
    if any(
        not isfinite(latency) or not isfinite(quality)
        for latency, quality in points.values()
    ):
        raise ValueError("Frontier points must be finite")
    return sorted(
        (
            name
            for name, (latency, quality) in points.items()
            if not any(
                other_latency <= latency
                and other_quality >= quality
                and (other_latency < latency or other_quality > quality)
                for other_latency, other_quality in points.values()
            )
        ),
        key=lambda name: (points[name][0], name),
    )
