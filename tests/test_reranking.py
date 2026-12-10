"""Greedy MMR and popularity controls on small lists."""

from math import log2

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from readams.reranking.mmr import exposure_novelty, rerank_positions, unit_vectors


def test_mmr_moves_dissimilar_item_and_respects_ranked_prefix():
    ids = np.array([40, 21, 11, 5])
    scores = np.array([1.0, 0.9, 0.8, 0.7])
    embeddings = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]])

    assert_array_equal(
        rerank_positions(ids, scores, embeddings, k=2, limit=3, relevance_weight=0.25),
        [0, 2],
    )
    assert_array_equal(
        rerank_positions(ids, scores, embeddings, k=2, limit=4, relevance_weight=0.25),
        [0, 3],
    )
    assert_array_equal(
        rerank_positions(ids, scores, embeddings, k=2, limit=4, relevance_weight=1),
        [0, 1],
    )


def test_deduplication_precedes_prefix_and_keep_first_scores_and_vectors():
    ids = np.array([40, 40, 21, 11])
    scores = np.array([1.0, 0.95, 0.9, 0.8])
    vectors = np.array([[1, 0], [-1, 0], [1, 0], [0, 1]])
    positions = rerank_positions(
        ids, scores, vectors, k=3, limit=3, relevance_weight=0.25
    )
    assert_array_equal(positions, [0, 3, 2])
    assert_array_equal(ids[positions], [40, 11, 21])


@pytest.mark.parametrize("ids", [[], [15], [15, 15], [15, 15, 7]])
def test_short_and_empty_lists_return_each_item_once_with_stable_ties(ids):
    items = np.array(ids, dtype=np.int64)
    scores = np.zeros(len(items))
    vectors = np.zeros((len(items), 2))
    positions = rerank_positions(
        items, scores, vectors, k=5, limit=5, relevance_weight=0
    )
    assert_array_equal(items[positions], list(dict.fromkeys(ids)))


def test_novelty_control_and_smoothed_exposure_self_information():
    bits = exposure_novelty(np.array([6, 1, 0]))
    assert bits == pytest.approx([log2(10 / 7), log2(5), log2(10)])
    novelty = (bits - bits.min()) / np.ptp(bits)
    positions = rerank_positions(
        np.array([10, 20, 30]),
        np.array([1.0, 0.7, 0.5]),
        np.eye(3),
        k=2,
        limit=3,
        relevance_weight=1,
        novelty=novelty,
        novelty_weight=1,
    )
    assert_array_equal(positions, [2, 1])
    with pytest.raises(ValueError, match="nonnegative"):
        exposure_novelty(np.array([1, -1]))


@pytest.mark.parametrize(
    ("ids", "scores", "vectors", "overrides", "error"),
    [
        ([1, -1], [2, 1], [[0, 1], [1, 0]], {}, "aligned"),
        ([1, 2], [1, 2], [[0, 1], [1, 0]], {}, "descending"),
        ([1, 2], [2, np.inf], [[0, 1], [1, 0]], {}, "finite scores"),
        ([1, 2], [2, 1], [[0, np.nan], [1, 0]], {}, "finite embeddings"),
        ([1, 2], [2, 1], [[0, 1], [1, 0]], {"limit": 1}, "prefix limit"),
        ([1, 2], [2, 1], [[0, 1], [1, 0]], {"relevance_weight": np.nan}, "weights"),
        ([1, 2], [2, 1], [[0, 1], [1, 0]], {"novelty_weight": 0.1}, "novelty values"),
        (
            [1, 2],
            [2, 1],
            [[0, 1], [1, 0]],
            {"novelty": np.array([1, 2])},
            "novelty values",
        ),
    ],
)
def test_invalid_rerank_inputs(ids, scores, vectors, overrides, error):
    with pytest.raises(ValueError, match=error):
        rerank_positions(
            np.array(ids),
            np.array(scores),
            np.array(vectors),
            **{"k": 2, "limit": 2, "relevance_weight": 0.5, **overrides},
        )


def test_cosine_normalization_and_score_scaling():
    vectors = np.array([[1e308, 1e308], [0, 0], [-2, -2]])
    assert unit_vectors(vectors) @ unit_vectors(vectors).T == pytest.approx(
        np.array([[1, 0, -1], [0, 0, 0], [-1, 0, 1]])
    )
    parameters = {"k": 3, "limit": 3, "relevance_weight": 0.65}
    scores = np.array([1.0, 0.0, -1.0])
    ids = np.array([20, 40, 10])
    assert_array_equal(
        rerank_positions(ids, scores, vectors, **parameters),
        rerank_positions(ids, scores * 1e308, vectors, **parameters),
    )


def test_greedy_selection_matches_direct_objective():
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(12, 5))
    scores = np.sort(rng.random(12))[::-1]
    ids = rng.permutation(12)
    novelty = rng.random(12)
    weight, blend, limit, k = 0.7, 0.25, 8, 4

    relevance = (scores[:limit] - scores[limit - 1]) / (scores[0] - scores[limit - 1])
    utility = (1 - blend) * relevance + blend * novelty[:limit]
    normalized = vectors[:limit] / np.linalg.norm(
        vectors[:limit], axis=1, keepdims=True
    )
    pairwise = (1 + normalized @ normalized.T) / 2
    expected = [int(utility.argmax())]
    while len(expected) < k:
        available = [slot for slot in range(limit) if slot not in expected]
        expected.append(
            max(
                available,
                key=lambda slot: (
                    weight * utility[slot]
                    - (1 - weight) * max(pairwise[slot, chosen] for chosen in expected)
                ),
            )
        )

    assert_array_equal(
        rerank_positions(
            ids,
            scores,
            vectors,
            k=k,
            limit=limit,
            relevance_weight=weight,
            novelty=novelty,
            novelty_weight=blend,
        ),
        expected,
    )


def test_matched_relevance_diversity_coverage_and_novelty_formulas():
    pytest.importorskip("lightgbm", reason="Install the ranking extra")
    pytest.importorskip("faiss", reason="Install the faiss extra")
    pytest.importorskip("torch", reason="Install the torch-cpu extra")
    import pandas as pd

    from readams.evaluation.reranking import RerankingConfig, evaluate_reranking
    from readams.ranking.examples import RankingExamples
    from readams.retrieval.faiss_index import ItemVectors

    rows = pd.DataFrame(
        {
            "video_id": [20, 10, 30, 40],
            "retrieval_rank": [2, 1, 3, 1],
            "group": [0, 0, 0, 1],
            "label": [1, 1, 0, 1],
            "mixed": [True, True, True, False],
        }
    )
    items = ItemVectors(
        np.array([10, 20, 30, 40]),
        np.array([[1, 0], [1, 0], [-1, 0], [0, 1]], dtype=np.float32),
        "cosine",
    )
    measured = evaluate_reranking(
        RankingExamples(rows, {}),
        np.array([1.0, 1.0, 0.9, 1.0]),
        items,
        np.array([1.0, 2.0, 4.0, 3.0]),
        (1, 2),
        RerankingConfig(limit=3, relevance_weights=(0.25,), novelty_weight=0),
    )
    baseline = measured["ranked"]["at_2"]
    diverse = measured["mmr_0.25"]["at_2"]
    assert baseline == pytest.approx(
        {
            "recall": 1,
            "ndcg": 1,
            "intra_list_diversity": 0,
            "lists_with_pairs": 1,
            "novelty_bits": 1.5,
            "mean_returned": 2,
            "distinct_items": 2,
            "catalogue_coverage": 0.5,
            "changed_order_fraction": 0,
        }
    )
    assert diverse["recall"] == 0.5
    assert diverse["ndcg"] == pytest.approx(1 / (1 + 1 / log2(3)))
    assert diverse["intra_list_diversity"] == 1
    assert diverse["catalogue_coverage"] == 0.5
    assert diverse["novelty_bits"] == 2.5
    assert diverse["changed_order_fraction"] == 1
    assert measured["mmr_0.25"]["at_1"]["intra_list_diversity"] is None
