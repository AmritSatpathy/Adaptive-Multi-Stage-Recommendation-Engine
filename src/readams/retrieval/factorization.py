"""CPU implicit ALS and Bayesian Personalized Ranking."""

from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.special import expit

from .baselines import ItemIds, Popularity, Request, TrainingData, _rank
from .pair_sampling import NegativeSource, PairSampler

Factors = NDArray[np.float64]


@dataclass(frozen=True)
class ALSConfig:
    factors: int = 24
    iterations: int = 6
    alpha: float = 20.0
    regularization: float = 0.1

    def __post_init__(self) -> None:
        if any(type(x) is not int or x <= 0 for x in (self.factors, self.iterations)):
            raise ValueError("ALS factors and iterations must be positive integers")
        if any(not np.isfinite(x) or x <= 0 for x in (self.alpha, self.regularization)):
            raise ValueError("ALS alpha and regularization must be finite and positive")


@dataclass(frozen=True)
class BPRConfig:
    factors: int = 24
    epochs: int = 6
    learning_rate: float = 0.05
    regularization: float = 0.01
    batch_size: int = 512

    def __post_init__(self) -> None:
        if any(
            type(x) is not int or x <= 0
            for x in (self.factors, self.epochs, self.batch_size)
        ):
            raise ValueError(
                "BPR factors, epochs and batch size must be positive integers"
            )
        if self.learning_rate <= 0 or not np.isfinite(self.learning_rate):
            raise ValueError("BPR learning rate must be finite and positive")
        if self.regularization < 0 or not np.isfinite(self.regularization):
            raise ValueError("BPR regularization must be finite and nonnegative")


class FactorRecommender:
    """Shared dot-product candidate ranking with a popularity fallback."""

    def _install(
        self,
        training: TrainingData,
        users: pd.Index,
        items: pd.Index,
        user_factors: Factors,
        item_factors: Factors,
    ) -> None:
        if not np.isfinite(user_factors).all() or not np.isfinite(item_factors).all():
            raise ValueError("Factor optimization produced non-finite weights")
        popularity = Popularity().fit(training)
        self._users = users
        self._items = items
        self._user_factors = user_factors
        self._item_factors = item_factors
        self._popularity = popularity

    def recommend(self, request: Request, candidates: ItemIds, k: int) -> ItemIds:
        return self.recommend_batch(np.array([request.user_id]), candidates, k)[0]

    def recommend_batch(
        self, users: ItemIds, candidates: ItemIds, k: int, *, time_ms: int | None = None
    ) -> list[ItemIds]:
        fallback = self._popularity.recommend(Request(0, 0), candidates, k)
        ranked = [fallback] * len(users)
        rows = self._users.get_indexer(users)
        columns = self._items.get_indexer(candidates)
        warm_rows = np.flatnonzero(rows >= 0)
        known = columns >= 0
        if k <= 0 or not known.any() or not len(warm_rows):
            return ranked
        learned = candidates[known]
        remainder = candidates[~known]
        tail = self._popularity.recommend(
            Request(0, 0), remainder, max(0, k - len(learned))
        )
        vectors = self._item_factors[columns[known]]
        scores = self._user_factors[rows[warm_rows]] @ vectors.T
        for row, scores_for_user in zip(warm_rows, scores, strict=True):
            top = _rank(learned, scores_for_user, k)
            ranked[row] = np.concatenate((top, tail)) if len(tail) else top
        return ranked

    @property
    def fit_counts(self) -> dict[str, int]:
        return {"factor_users": len(self._users), "factor_items": len(self._items)}


def _als_update(
    counts: csr_matrix, fixed: Factors, alpha: float, regularization: float
) -> Factors:
    """Solve one weighted least-squares normal equation per sparse row."""
    factors = fixed.shape[1]
    common = fixed.T @ fixed + regularization * np.eye(factors)
    result = np.empty((counts.shape[0], factors))
    for row in range(counts.shape[0]):
        entries = slice(counts.indptr[row], counts.indptr[row + 1])
        vectors = fixed[counts.indices[entries]]
        extra = alpha * counts.data[entries]
        system = common + (vectors.T * extra) @ vectors
        result[row] = np.linalg.solve(system, vectors.T @ (1 + extra))
    return result


class ImplicitALS(FactorRecommender):
    def __init__(self, config: ALSConfig = ALSConfig(), seed: int = 42) -> None:
        self.config = config
        self.seed = seed

    def fit(self, training: TrainingData) -> Self:
        rng = np.random.default_rng(self.seed)
        positives = training.positives
        users, rows = np.unique(positives["user_id"].to_numpy(), return_inverse=True)
        items, columns = np.unique(
            positives["video_id"].to_numpy(), return_inverse=True
        )
        counts = csr_matrix(
            (np.ones(len(positives)), (rows, columns)), shape=(len(users), len(items))
        )
        transpose = counts.T.tocsr()
        item_factors = rng.normal(0, 0.1, size=(len(items), self.config.factors))
        for _ in range(self.config.iterations):
            user_factors = _als_update(
                counts, item_factors, self.config.alpha, self.config.regularization
            )
            item_factors = _als_update(
                transpose, user_factors, self.config.alpha, self.config.regularization
            )
        self._install(
            training, pd.Index(users), pd.Index(items), user_factors, item_factors
        )
        return self


def _bpr_step(
    user_factors: Factors,
    item_factors: Factors,
    users: ItemIds,
    positives: ItemIds,
    negatives: ItemIds,
    learning_rate: float,
    regularization: float,
) -> None:
    """Apply a simultaneous SGD step, accumulating repeated row contributions."""
    user = user_factors[users]
    positive = item_factors[positives]
    negative = item_factors[negatives]
    difference = positive - negative
    gradient = expit(-np.einsum("ij,ij->i", user, difference))[:, None]
    np.add.at(
        user_factors,
        users,
        learning_rate * (gradient * difference - regularization * user),
    )
    np.add.at(
        item_factors,
        positives,
        learning_rate * (gradient * user - regularization * positive),
    )
    np.add.at(
        item_factors,
        negatives,
        learning_rate * (-gradient * user - regularization * negative),
    )


class BPR(FactorRecommender):
    def __init__(
        self,
        source: NegativeSource,
        config: BPRConfig = BPRConfig(),
        seed: int = 42,
    ) -> None:
        self.source = source
        self.config = config
        self.seed = seed

    def fit(self, training: TrainingData) -> Self:
        sampler = PairSampler(training, self.source)
        initialization, sampling, shuffling = np.random.SeedSequence(self.seed).spawn(3)
        rng = np.random.default_rng(initialization)
        sample_rng = np.random.default_rng(sampling)
        shuffle_rng = np.random.default_rng(shuffling)
        user_factors = rng.normal(
            0, 0.1, size=(len(sampler.users), self.config.factors)
        )
        item_factors = rng.normal(
            0, 0.1, size=(len(sampler.items), self.config.factors)
        )
        used_users = np.zeros(len(sampler.users), dtype=bool)
        used_items = np.zeros(len(sampler.items), dtype=bool)
        pairs_per_epoch: list[int] = []
        for _ in range(self.config.epochs):
            pairs = sampler.sample(sample_rng)
            used_users[pairs.users] = True
            used_items[pairs.positives] = True
            used_items[pairs.negatives] = True
            pairs_per_epoch.append(len(pairs.users))
            order = shuffle_rng.permutation(len(pairs.users))
            for start in range(0, len(order), self.config.batch_size):
                batch = order[start : start + self.config.batch_size]
                _bpr_step(
                    user_factors,
                    item_factors,
                    pairs.users[batch],
                    pairs.positives[batch],
                    pairs.negatives[batch],
                    self.config.learning_rate,
                    self.config.regularization,
                )
        self._install(
            training,
            sampler.users[used_users],
            sampler.items[used_items],
            user_factors[used_users],
            item_factors[used_items],
        )
        self.anchors = sampler.anchor_count
        self.pairs_per_epoch = pairs_per_epoch
        return self
