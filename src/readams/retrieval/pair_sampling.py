"""Point-in-time negative sampling over standard training exposures."""

from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np
import pandas as pd

from .baselines import ItemIds, TrainingData

NegativeSource = Literal["exposed", "unobserved"]
Proposal = Literal["uniform", "popularity"]
_NEVER = np.iinfo(np.int64).max


@dataclass(frozen=True)
class SampledPairs:
    """Encoded training pairs and the availability of their negative evidence."""

    users: ItemIds
    positives: ItemIds
    negatives: ItemIds
    positive_time_ms: ItemIds
    source: NegativeSource
    negative_time_ms: ItemIds | None


class PairSampler:
    """Uniformly sample one eligible negative for each supported positive event."""

    def __init__(
        self,
        training: TrainingData,
        source: NegativeSource,
        proposal: Proposal = "uniform",
    ) -> None:
        history = training.history
        if history is None:
            raise ValueError(
                "BPR needs standard exposure history and resolved negatives"
            )
        if source not in ("exposed", "unobserved"):
            raise ValueError("Negative source must be exposed or unobserved")
        if proposal not in ("uniform", "popularity") or (
            source == "exposed" and proposal != "uniform"
        ):
            raise ValueError("Popularity proposals require the unobserved pool")

        self.source = source
        self.users = pd.Index(np.sort(history.exposures["user_id"].unique()))
        self.items = pd.Index(np.sort(history.exposures["video_id"].unique()))
        anchors = training.positives[["user_id", "time_ms", "video_id"]].sort_values(
            ["user_id", "time_ms", "video_id"], kind="stable"
        )
        self._users, self._positives = self._encode(anchors)
        self._time = anchors["time_ms"].to_numpy(dtype=np.int64)
        self.anchor_count = len(anchors)
        self.anchors = anchors

        if source == "unobserved":
            if proposal == "uniform":
                first_seen = history.exposures.groupby("video_id")["time_ms"].min()
                first_seen = first_seen.sort_values(kind="stable")
                self._items = self.items.get_indexer(first_seen.index)
                self._negative_time = first_seen.to_numpy(dtype=np.int64)
            else:
                keys = ["time_ms", "user_id", "video_id"]
                if "tab" in history.exposures:
                    keys.append("tab")
                events = (
                    history.exposures[keys]
                    .drop_duplicates()
                    .sort_values(keys, kind="stable")
                )
                self._items = self.items.get_indexer(events["video_id"])
                self._negative_time = events["time_ms"].to_numpy(dtype=np.int64)
            self._start = np.zeros(self.anchor_count, dtype=np.int64)
            self._stop = np.searchsorted(self._negative_time, self._time, side="left")
            self._blocked_before = self._time
            self._first_blocked = self._first_times(history.exposures)
        else:
            zeros = (
                history.negatives.groupby(["user_id", "video_id"], as_index=False)[
                    "time_ms"
                ]
                .min()
                .sort_values(["user_id", "time_ms", "video_id"])
            )
            zero_users, self._items = self._encode(zeros)
            self._negative_time = zeros["time_ms"].to_numpy(dtype=np.int64)
            self._blocked_before = self._time - history.label_lag_ms
            offsets = np.searchsorted(zero_users, np.arange(len(self.users) + 1))
            self._start = offsets[self._users]
            self._stop = self._start.copy()
            anchor_offsets = np.searchsorted(
                self._users, np.arange(len(self.users) + 1)
            )
            for start, stop in pairwise(anchor_offsets):
                if start == stop:
                    continue
                user = self._users[start]
                left, right = offsets[user : user + 2]
                self._stop[start:stop] += np.searchsorted(
                    self._negative_time[left:right],
                    self._blocked_before[start:stop],
                    side="left",
                )
            self._first_blocked = self._first_times(anchors)

    def _encode(self, rows: pd.DataFrame) -> tuple[ItemIds, ItemIds]:
        users = self.users.get_indexer(rows["user_id"])
        items = self.items.get_indexer(rows["video_id"])
        if (users < 0).any() or (items < 0).any():
            raise ValueError(
                "Training outcomes contain IDs absent from standard exposures"
            )
        return users, items

    def _first_times(self, rows: pd.DataFrame) -> tuple[ItemIds, ItemIds]:
        first = rows.groupby(["user_id", "video_id"], as_index=False)["time_ms"].min()
        users, items = self._encode(first)
        # The groupby orders by the same raw user and item IDs used in the encoding.
        return users * len(self.items) + items, first["time_ms"].to_numpy(
            dtype=np.int64
        )

    def _valid(self, anchors: ItemIds, proposals: ItemIds) -> np.ndarray:
        candidates = self._items[proposals]
        keys, times = self._first_blocked
        earliest = np.full(len(anchors), _NEVER, dtype=np.int64)
        if len(keys):
            query = self._users[anchors] * len(self.items) + candidates
            index = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
            present = keys[index] == query
            earliest[present] = times[index[present]]
        return (candidates != self._positives[anchors]) & (
            earliest >= self._blocked_before[anchors]
        )

    def _draw(self, rng: np.random.Generator) -> ItemIds:
        sampled = np.full(self.anchor_count, -1, dtype=np.int64)
        pending = np.flatnonzero(self._start < self._stop)
        # A few vectorized draws handle sparse histories. Scan the remaining short
        # or saturated pools to guarantee termination and preserve uniform sampling.
        for _ in range(8):
            if not len(pending):
                break
            proposals = rng.integers(self._start[pending], self._stop[pending])
            valid = self._valid(pending, proposals)
            sampled[pending[valid]] = proposals[valid]
            pending = pending[~valid]
        for anchor in pending:
            proposals = np.arange(self._start[anchor], self._stop[anchor])
            valid = self._valid(np.full(len(proposals), anchor), proposals)
            if valid.any():
                sampled[anchor] = rng.choice(proposals[valid])
        return sampled

    def draw_items(self, rng: np.random.Generator) -> ItemIds:
        """Return one encoded item per anchor with -1 for absent support."""
        sampled = self._draw(rng)
        supported = sampled >= 0
        sampled[supported] = self._items[sampled[supported]]
        return sampled

    def sample(self, rng: np.random.Generator) -> SampledPairs:
        sampled = self._draw(rng)
        used = sampled >= 0
        negatives = sampled[used]
        return SampledPairs(
            users=self._users[used],
            positives=self._positives[used],
            negatives=self._items[negatives],
            positive_time_ms=self._time[used],
            source=self.source,
            negative_time_ms=self._negative_time[negatives]
            if self.source == "exposed"
            else None,
        )
