import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from readams.retrieval.baselines import ExposureHistory, Request, TrainingData
from readams.retrieval.factorization import (
    BPR,
    ALSConfig,
    BPRConfig,
    ImplicitALS,
    _als_update,
    _bpr_step,
)
from readams.retrieval.pair_sampling import PairSampler


def _rows(*events: tuple[int, int, int]) -> pd.DataFrame:
    return pd.DataFrame(
        events, columns=["user_id", "video_id", "time_ms"], dtype=np.int64
    )


@pytest.fixture
def training() -> TrainingData:
    positives = _rows((0, 12, 9), (0, 16, 20), (0, 18, 26))
    negatives = _rows((0, 10, 2), (0, 12, 4), (0, 19, 15), (0, 15, 17))
    exposures = pd.concat(
        [
            positives,
            negatives,
            _rows((0, 11, 3), (5, 13, 5), (5, 14, 20), (5, 17, 21)),
        ]
    )
    return TrainingData(positives, 40, ExposureHistory(exposures, negatives, 5))


def test_als_sparse_update_matches_dense_weighted_objective() -> None:
    events = np.array([[2, 0, 1], [0, 1, 0], [0, 0, 0]])
    fixed = np.array([[0.2, 0.1], [0.1, -0.3], [0.4, 0.2]])
    alpha, regularization = 4.0, 0.1
    confidence = 1 + alpha * events
    preferences = events > 0
    updated = _als_update(csr_matrix(events), fixed, alpha, regularization)
    dense = np.array(
        [
            np.linalg.solve(
                fixed.T @ np.diag(grade) @ fixed + regularization * np.eye(2),
                fixed.T @ (grade * target),
            )
            for grade, target in zip(confidence, preferences, strict=True)
        ]
    )
    np.testing.assert_allclose(updated, dense, atol=1e-12)
    assert (updated[2] == 0).all()
    objective = np.sum(confidence * (preferences - updated @ fixed.T) ** 2)
    objective += regularization * np.sum(updated**2)
    assert objective < np.sum(confidence * preferences**2)


def test_als_seed_and_batch_ranking_preserve_the_candidate_contract(
    training: TrainingData,
) -> None:
    config = ALSConfig(factors=3, iterations=2)
    first = ImplicitALS(config, seed=42).fit(training)
    second = ImplicitALS(config, seed=42).fit(training)
    np.testing.assert_array_equal(first._item_factors, second._item_factors)
    candidates = np.array([10, 12, 16, 18, 99])
    users = np.array([0, 444])
    batch = first.recommend_batch(users, candidates, 4)
    for user, ranked in zip(users, batch, strict=True):
        np.testing.assert_array_equal(
            ranked, first.recommend(Request(int(user), 50), candidates, 4)
        )
        assert len(set(ranked)) == 4
        assert set(ranked) <= set(candidates)
    assert batch[1].tolist() == [12, 16, 18, 10]
    assert batch[0][-1] == 10


def _bpr_objective(user: np.ndarray, items: np.ndarray, regularization: float) -> float:
    scores = user @ (items[0] - items[1])
    penalty = regularization * (np.sum(user**2) + np.sum(items**2)) / 2
    return float(2 * (np.logaddexp(0, -scores).sum() + penalty))


def test_bpr_step_matches_gradient_and_improves_fixed_pair_objective() -> None:
    user = np.array([[0.1, -0.3]])
    items = np.array([[0.2, -0.1], [-0.2, 0.1]])
    learning_rate, regularization = 0.03, 0.05
    gradients = []
    for weights in (user, items):
        gradient = np.empty_like(weights)
        for index in np.ndindex(weights.shape):
            initial = weights[index]
            weights[index] = initial + 1e-6
            above = _bpr_objective(user, items, regularization)
            weights[index] = initial - 1e-6
            below = _bpr_objective(user, items, regularization)
            weights[index] = initial
            gradient[index] = (above - below) / 2e-6
        gradients.append(gradient)
    initial_loss = _bpr_objective(user, items, regularization)
    expected_user = user - learning_rate * gradients[0]
    expected_items = items - learning_rate * gradients[1]
    pair_rows = np.array([0, 0])
    _bpr_step(
        user,
        items,
        pair_rows,
        pair_rows,
        np.array([1, 1]),
        learning_rate,
        regularization,
    )
    np.testing.assert_allclose(user, expected_user, atol=1e-10)
    np.testing.assert_allclose(items, expected_items, atol=1e-10)
    assert _bpr_objective(user, items, regularization) < initial_loss


def test_exposed_sampling_respects_maturity_and_prior_positive_mask(
    training: TrainingData,
) -> None:
    sampler = PairSampler(training, "exposed")
    pairs = sampler.sample(np.random.default_rng(42))
    sampled = sampler.items.take(pairs.negatives).tolist()
    assert pairs.source == "exposed"
    assert pairs.positive_time_ms.tolist() == [9, 20, 26]
    assert sampled[:2] == [10, 10]
    assert sampled[2] in {10, 15, 19}
    assert 12 not in sampled
    assert pairs.negative_time_ms is not None
    assert (pairs.negative_time_ms < pairs.positive_time_ms - 5).all()


def test_unobserved_sampling_excludes_prior_raw_exposures_and_future_or_tied_items(
    training: TrainingData,
) -> None:
    sampler = PairSampler(training, "unobserved")
    last_choices = set()
    for seed in range(20):
        pairs = sampler.sample(np.random.default_rng(seed))
        sampled = sampler.items.take(pairs.negatives).tolist()
        assert pairs.source == "unobserved"
        assert pairs.negative_time_ms is None
        assert pairs.positive_time_ms.tolist() == [9, 20, 26]
        assert sampled[:2] == [13, 13]
        last_choices.add(sampled[2])
    assert last_choices == {13, 14, 17}


@pytest.mark.parametrize("source", ["exposed", "unobserved"])
def test_saturated_candidate_pool_yields_no_pair(source: str) -> None:
    positives = _rows((1, 8, 90))
    negatives = _rows((1, 8, 80))
    history = ExposureHistory(pd.concat([positives, negatives]), negatives, 0)
    train = TrainingData(positives, 100, history)
    model = BPR(source, BPRConfig(factors=2, epochs=2)).fit(train)
    assert model.pairs_per_epoch == [0, 0]
    assert model.fit_counts == {"factor_users": 0, "factor_items": 0}
    assert model.recommend(Request(1, 100), np.array([3, 4, 8]), 2).tolist() == [8, 3]


def test_models_fall_back_when_training_has_no_mature_positives() -> None:
    empty = _rows()
    exposure = _rows((1, 8, 90))
    snapshot = TrainingData(empty, 100, ExposureHistory(exposure, exposure))
    for model in (ImplicitALS(), BPR("exposed"), BPR("unobserved")):
        model.fit(snapshot)
        assert model.fit_counts == {"factor_users": 0, "factor_items": 0}
        assert model.recommend(Request(1, 100), np.array([8, 10]), 2).tolist() == [
            8,
            10,
        ]


def test_bpr_fits_reproducibly_and_keeps_both_negative_sources_distinct(
    training: TrainingData,
) -> None:
    config = BPRConfig(factors=3, epochs=3, batch_size=2)
    first = BPR("exposed", config, seed=2).fit(training)
    second = BPR("exposed", config, seed=2).fit(training)
    alternate = BPR("unobserved", config, seed=2).fit(training)
    assert (
        first.pairs_per_epoch
        == second.pairs_per_epoch
        == alternate.pairs_per_epoch
        == [3, 3, 3]
    )
    np.testing.assert_array_equal(first._item_factors, second._item_factors)
    assert 10 in first._items
    assert 13 in alternate._items
    assert 10 not in alternate._items


def test_training_rejects_future_exposures_and_immature_negative_outcomes() -> None:
    positive = _rows((1, 2, 80))
    future = ExposureHistory(_rows((2, 2, 100)), _rows(), 5)
    immature = ExposureHistory(positive, _rows((1, 2, 95)), 5)
    for history in (future, immature):
        with pytest.raises(ValueError, match="training time bounds"):
            TrainingData(positive, 100, history)
