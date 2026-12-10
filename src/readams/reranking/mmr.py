"""Greedy Maximal Marginal Relevance over an upstream ranked prefix."""

import numpy as np
from numpy.typing import NDArray

from readams.retrieval.baselines import ItemIds


def unit_vectors(vectors: NDArray[np.floating]) -> NDArray[np.float64]:
    """Normalize item vectors, using a zero vector as a neutral cosine signal."""
    vectors = np.asarray(vectors, dtype=np.float64)
    # Rescale before computing the norm to avoid overflow for large values.
    scale = np.abs(vectors).max(axis=1, keepdims=True)
    scaled = vectors / np.where(scale == 0, 1, scale)
    length = np.linalg.norm(scaled, axis=1, keepdims=True)
    return scaled / np.where(length == 0, 1, length)


def rerank_positions(
    item_ids: ItemIds,
    scores: NDArray[np.floating],
    embeddings: NDArray[np.floating],
    *,
    k: int,
    limit: int,
    relevance_weight: float,
    novelty: NDArray[np.floating] | None = None,
    novelty_weight: float = 0.0,
) -> ItemIds:
    """Return original positions. Inputs are aligned in descending upstream score order.

    Keep the first occurrence of each raw ID before applying the work limit.
    Ties preserve upstream order. Optional novelty values must be in [0, 1].
    """
    if type(k) is not int or type(limit) is not int or not 0 < k <= limit:
        raise ValueError(
            "Re-ranking requires positive k no larger than the prefix limit"
        )
    if not 0 <= relevance_weight <= 1 or not 0 <= novelty_weight <= 1:
        raise ValueError("Relevance and novelty weights must be in [0, 1]")
    if (
        item_ids.ndim != 1
        or not np.issubdtype(item_ids.dtype, np.integer)
        or (item_ids < 0).any()
        or scores.shape != item_ids.shape
        or not np.isfinite(scores).all()
        or (scores[1:] > scores[:-1]).any()
        or embeddings.ndim != 2
        or len(embeddings) != len(item_ids)
        or not embeddings.shape[1]
    ):
        raise ValueError(
            "Re-ranking requires aligned IDs, descending finite scores and vectors"
        )
    if (novelty_weight and novelty is None) or (
        novelty is not None
        and (
            novelty.shape != item_ids.shape
            or not ((0 <= novelty) & (novelty <= 1)).all()
        )
    ):
        raise ValueError("Re-ranking requires aligned novelty values in [0, 1]")

    _, first = np.unique(item_ids, return_index=True)
    prefix = np.sort(first)[:limit]
    count = min(k, len(prefix))
    if not count or (relevance_weight == 1 and novelty_weight == 0):
        return prefix[:count]

    values = scores[prefix].astype(np.float64)
    scale = max(abs(values[0]), abs(values[-1]))
    if scale:
        values /= scale
    span = values[0] - values[-1]
    utility = (values - values[-1]) / span if span else np.zeros_like(values)
    if novelty_weight and novelty is not None:
        utility = (1 - novelty_weight) * utility + novelty_weight * novelty[prefix]

    vectors = None
    if relevance_weight < 1 and count > 1:
        vectors = embeddings[prefix]
        if not np.isfinite(vectors).all():
            raise ValueError("MMR requires finite embeddings in the active prefix")
        vectors = unit_vectors(vectors)

    chosen = np.empty(count, dtype=np.int64)
    available = np.ones(len(prefix), dtype=bool)
    redundancy = np.zeros(len(prefix), dtype=np.float64)
    for step in range(count):
        value = (
            relevance_weight * utility - (1 - relevance_weight) * redundancy
            if step
            else utility
        )
        best = int(np.argmax(np.where(available, value, -np.inf)))
        chosen[step] = best
        available[best] = False
        if vectors is not None and step + 1 < count:
            similarity = (1 + np.clip(vectors @ vectors[best], -1, 1)) / 2
            np.maximum(redundancy, similarity, out=redundancy)
    return prefix[chosen]


def exposure_novelty(counts: ItemIds) -> NDArray[np.float64]:
    """Self-information in bits for add-one-smoothed catalogue exposure shares."""
    if counts.ndim != 1 or not len(counts) or (counts < 0).any():
        raise ValueError("Novelty requires a nonempty catalogue of nonnegative counts")
    smoothed = counts.astype(np.float64) + 1
    return np.log2(smoothed.sum() / smoothed)
