"""CPU retrieval baselines with a common fit and recommendation interface."""

from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from readams.data.schema import DAY_MS

ItemIds = NDArray[np.int64]
Scores = NDArray[np.float64]


@dataclass(frozen=True)
class ExposureHistory:
    """Standard training exposures and resolved zero outcomes for pair sampling."""

    exposures: pd.DataFrame
    negatives: pd.DataFrame
    label_lag_ms: int = 0


@dataclass(frozen=True)
class TrainingData:
    positives: pd.DataFrame
    cutoff_ms: int
    history: ExposureHistory | None = None

    def __post_init__(self) -> None:
        if self.positives["time_ms"].ge(self.cutoff_ms).any():
            raise ValueError("Training positives must strictly precede the fit cutoff")
        if self.history is not None:
            if self.history.label_lag_ms < 0:
                raise ValueError("The training-label lag must be nonnegative")
            label_cutoff = self.cutoff_ms - self.history.label_lag_ms
            if (
                self.history.exposures["time_ms"].ge(self.cutoff_ms).any()
                or self.history.negatives["time_ms"].ge(label_cutoff).any()
                or self.positives["time_ms"].ge(label_cutoff).any()
            ):
                raise ValueError(
                    "Exposure history or outcomes exceed the training time bounds"
                )


@dataclass(frozen=True)
class Request:
    user_id: int
    time_ms: int


class Ranker(Protocol):
    def recommend(self, request: Request, candidates: ItemIds, k: int) -> ItemIds:
        """Return up to k distinct items from the supplied ascending, unique raw IDs."""
        ...


class Recommender(Ranker, Protocol):
    def fit(self, training: TrainingData) -> Self: ...


@runtime_checkable
class BatchedRanker(Protocol):
    def recommend_batch(
        self, users: ItemIds, candidates: ItemIds, k: int, *, time_ms: int | None = None
    ) -> list[ItemIds]: ...


def _rank(candidates: ItemIds, scores: Scores, k: int) -> ItemIds:
    if not 0 < k < len(candidates):
        return candidates[np.lexsort((candidates, -scores))[: max(0, k)]]
    boundary = np.partition(scores, -k)[-k]
    higher = np.flatnonzero(scores > boundary)
    tied = np.flatnonzero(scores == boundary)[: k - len(higher)]
    selected = np.concatenate((higher, tied))
    return candidates[selected[np.lexsort((candidates[selected], -scores[selected]))]]


class RandomRecommender:
    def __init__(self, seed: int) -> None:
        self.seed = seed

    def fit(self, training: TrainingData) -> Self:
        return self

    def recommend(self, request: Request, candidates: ItemIds, k: int) -> ItemIds:
        rng = np.random.default_rng([self.seed, request.user_id, request.time_ms])
        indices = rng.choice(
            len(candidates), size=max(0, min(k, len(candidates))), replace=False
        )
        return candidates[indices]


class Popularity:
    def __init__(self, half_life_days: float | None = None) -> None:
        if half_life_days is not None and (
            not np.isfinite(half_life_days) or half_life_days <= 0
        ):
            raise ValueError("The popularity half-life must be finite and positive")
        self.half_life_days = half_life_days

    def fit(self, training: TrainingData) -> Self:
        events = training.positives
        weights = np.ones(len(events))
        if self.half_life_days is not None:
            age_days = (training.cutoff_ms - events["time_ms"].to_numpy()) / DAY_MS
            with np.errstate(over="ignore"):
                weights = np.exp2(-age_days / self.half_life_days)
        self._counts = pd.Series(weights).groupby(events["video_id"].to_numpy()).sum()
        return self

    def score(self, candidates: ItemIds) -> Scores:
        return self._counts.reindex(candidates, fill_value=0).to_numpy()

    def recommend(self, request: Request, candidates: ItemIds, k: int) -> ItemIds:
        return _rank(candidates, self.score(candidates), k)


def _top_cosine_neighbors(matrix: csr_matrix, limit: int) -> csr_matrix:
    frequencies = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
    item_count = matrix.shape[1]
    indices: list[int] = []
    values: list[float] = []
    pointers = [0]
    for start in range(0, item_count, 256):
        counts = (matrix[:, start : start + 256].T @ matrix).tocsr()
        for offset in range(counts.shape[0]):
            item = start + offset
            window = slice(counts.indptr[offset], counts.indptr[offset + 1])
            neighbors = counts.indices[window]
            other = neighbors != item
            neighbors = neighbors[other]
            similarity = counts.data[window][other] / np.sqrt(
                frequencies[item] * frequencies[neighbors]
            )
            top = np.lexsort((neighbors, -similarity))[:limit]
            indices.extend(neighbors[top].tolist())
            values.extend(similarity[top].tolist())
            pointers.append(len(indices))
    return csr_matrix((values, indices, pointers), shape=(item_count, item_count))


class ItemItemCF:
    """Mean affinity to a user's distinct positive items in the training snapshot."""

    def __init__(self, neighbors: int = 100) -> None:
        if type(neighbors) is not int or neighbors <= 0:
            raise ValueError("neighbors must be a positive integer")
        self.neighbors = neighbors
        self._popularity = Popularity()

    def fit(self, training: TrainingData) -> Self:
        self._popularity.fit(training)
        pairs = training.positives.drop_duplicates(["user_id", "video_id"])
        users, user_rows = np.unique(pairs["user_id"].to_numpy(), return_inverse=True)
        items, item_columns = np.unique(
            pairs["video_id"].to_numpy(), return_inverse=True
        )
        self._users = pd.Index(users)
        self._items = pd.Index(items)
        self._history = csr_matrix(
            (np.ones(len(pairs), dtype=np.int32), (user_rows, item_columns)),
            shape=(len(users), len(items)),
        )
        self._similarity = _top_cosine_neighbors(self._history, self.neighbors)
        return self

    def recommend(self, request: Request, candidates: ItemIds, k: int) -> ItemIds:
        popularity = self._popularity.score(candidates)
        if request.user_id not in self._users:
            return _rank(candidates, popularity, k)
        history = self._history.getrow(self._users.get_loc(request.user_id))
        affinity = (history @ self._similarity).toarray().ravel() / history.nnz
        scores = np.append(affinity, 0.0)[self._items.get_indexer(candidates)]
        # Keep positive affinity ahead of the popularity fallback for zero-affinity items.
        scores = np.where(scores > 0, scores, -1.0 / (1.0 + popularity))
        return _rank(candidates, scores, k)
