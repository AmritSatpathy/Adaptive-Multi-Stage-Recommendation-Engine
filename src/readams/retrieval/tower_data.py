"""Point-in-time inputs for the two towers."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from readams.data.schema import CHINA_OFFSET_MS, DAY_MS, EXPOSURE_KEYS

from .baselines import ItemIds, TrainingData

FloatFeatures = NDArray[np.float32]
USER_FEATURES = 4
ITEM_FEATURES = 2
_NEVER = np.iinfo(np.int64).max
_TIMELINE_KEY = np.dtype([("user", np.int64), ("time", np.int64)])


@dataclass(frozen=True)
class UserInputs:
    ids: ItemIds
    histories: ItemIds
    numeric: FloatFeatures


def _keys(users: ItemIds, times: ItemIds) -> np.ndarray:
    result = np.empty(len(users), dtype=_TIMELINE_KEY)
    result["user"], result["time"] = users, times
    return result


class _Timeline:
    def __init__(self, users: ItemIds, times: ItemIds, items: ItemIds) -> None:
        order = np.lexsort((items, times, users))
        self.keys = _keys(users[order], times[order])
        self.items = items[order]

    def bounds(self, users: ItemIds, times: ItemIds) -> tuple[ItemIds, ItemIds]:
        start = np.searchsorted(self.keys["user"], users)
        end = np.searchsorted(self.keys, _keys(users, times))
        return start, end


class TowerData:
    """Frozen standard-training catalogue and histories with strict as-of reads."""

    def __init__(self, training: TrainingData, catalogue: Path) -> None:
        if training.history is None:
            raise ValueError("Two-tower training requires standard exposure history")
        self.lag_ms = training.history.label_lag_ms
        raw = training.history.exposures
        keys = [key for key in EXPOSURE_KEYS if key in raw]
        exposures = raw.drop_duplicates(keys)
        self.users = pd.Index(np.sort(exposures["user_id"].unique()))
        self.items = pd.Index(np.sort(exposures["video_id"].unique()))
        self.anchors = training.positives[
            ["user_id", "time_ms", "video_id"]
        ].sort_values(["user_id", "time_ms", "video_id"], kind="stable")
        self.positive_users = self.encode_users(self.anchors["user_id"])
        self.positive_items = self.encode_items(self.anchors["video_id"])
        self.positive_times = self.anchors["time_ms"].to_numpy(dtype=np.int64)
        self._positive = _Timeline(
            self.positive_users, self.positive_times, self.positive_items
        )
        self._exposure = _Timeline(
            self.encode_users(exposures["user_id"]),
            exposures["time_ms"].to_numpy(dtype=np.int64),
            self.encode_items(exposures["video_id"]),
        )
        first_seen = exposures.groupby("video_id")["time_ms"].min().reindex(self.items)
        self.first_seen = np.r_[_NEVER, first_seen.to_numpy(dtype=np.int64)]
        first = self.anchors.groupby(["user_id", "video_id"], as_index=False)[
            "time_ms"
        ].min()
        self._positive_keys = self._pair_keys(
            self.encode_users(first["user_id"]), self.encode_items(first["video_id"])
        )
        self._positive_first = first["time_ms"].to_numpy(dtype=np.int64)
        self.item_features = self._static_features(catalogue)

    def encode_users(self, raw: ItemIds | pd.Series) -> ItemIds:
        return self.users.get_indexer(raw) + 1

    def encode_items(self, raw: ItemIds | pd.Series) -> ItemIds:
        return self.items.get_indexer(raw) + 1

    def prior_exposure_counts(self, users: ItemIds, times: ItemIds) -> ItemIds:
        start, end = self._exposure.bounds(users, times)
        return end - start

    def _pair_keys(self, user: ItemIds, item: ItemIds) -> ItemIds:
        return user * len(self.first_seen) + item

    def _static_features(self, catalogue: Path) -> FloatFeatures:
        rows = pd.read_csv(catalogue, usecols=["video_id", "upload_date"]).set_index(
            "video_id"
        )
        if not rows.index.is_unique:
            raise ValueError("Catalogue upload metadata must have unique video IDs")
        dates = pd.to_datetime(rows["upload_date"].reindex(self.items), errors="coerce")
        days = (dates - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.float64)
        exposure_days = (self.first_seen[1:] + CHINA_OFFSET_MS) // DAY_MS
        known = np.isfinite(days) & (days < exposure_days)
        features = np.zeros((len(self.items) + 1, ITEM_FEATURES), dtype=np.float32)
        features[1:, 0] = np.where(known, (days - 18_262) / 365.25, 0.0)
        features[1:, 1] = known
        return features

    def user_inputs(
        self, users: ItemIds, times: ItemIds, history_size: int
    ) -> UserInputs:
        start, end = self._positive.bounds(users, times - self.lag_ms)
        history = np.zeros((len(users), history_size), dtype=np.int64)
        if len(self._positive.items) and history_size:
            offsets = end[:, None] - np.arange(1, history_size + 1)
            history = np.where(
                offsets >= start[:, None], self._positive.items[offsets.clip(min=0)], 0
            )
        exp_start, exp_end = self._exposure.bounds(users, times)
        exposures = exp_end - exp_start
        age = np.zeros(len(times), dtype=np.float64)
        seen = exposures > 0
        age[seen] = (
            times[seen] - self._exposure.keys["time"][exp_end[seen] - 1]
        ) / 3_600_000
        numeric = np.column_stack(
            (np.log1p(exposures), np.log1p(age), seen, np.log1p(end - start))
        ).astype(np.float32)
        return UserInputs(users, history, numeric)

    def in_batch_mask(
        self, users: ItemIds, positives: ItemIds, times: ItemIds
    ) -> NDArray[np.bool_]:
        keys = self._pair_keys(users[:, None], positives[None, :])
        valid = (self.first_seen[positives] < times[:, None]) & (
            positives[:, None] != positives[None, :]
        )
        if len(self._positive_keys):
            index = np.searchsorted(self._positive_keys, keys).clip(
                max=len(self._positive_keys) - 1
            )
            known = (self._positive_keys[index] == keys) & (
                self._positive_first[index] < times[:, None] - self.lag_ms
            )
            valid &= ~known
        np.fill_diagonal(valid, True)
        return valid
