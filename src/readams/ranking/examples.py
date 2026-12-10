"""Build labeled ranking windows and compute point-in-time features."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from readams.data.schema import CHINA_OFFSET_MS, DAY_MS, EXPOSURE_KEYS
from readams.evaluation.baselines import resolve_exposure_labels
from readams.retrieval.baselines import ItemIds, TrainingData
from readams.retrieval.tower_data import TowerData, _Timeline

WINDOW = ["anchor_ms", "user_id", "tab"]
FEATURES = (
    "retrieval_score",
    "log_retrieval_rank",
    "retrieval_fallback",
    "user_log_exposures",
    "user_log_recency",
    "user_has_history",
    "user_log_mature_positives",
    "item_log_exposures",
    "item_log_mature_positives",
    "item_smoothed_positive_rate",
    "item_upload_date",
    "item_upload_known",
    "user_item_log_exposures",
    "tab",
)


@dataclass(frozen=True)
class Retrieved:
    ids: ItemIds
    scores: NDArray[np.floating]
    fallback: NDArray[np.bool_]


class CandidateGenerator(Protocol):
    @property
    def item_ids(self) -> ItemIds: ...

    def retrieve(self, users: ItemIds, anchor_ms: int, width: int) -> Retrieved: ...


@dataclass(frozen=True)
class RankingExamples:
    rows: pd.DataFrame
    audit: dict[str, object]

    @property
    def mixed(self) -> pd.DataFrame:
        return self.rows.loc[self.rows["mixed"]]


def _join_retrieved(
    support: pd.DataFrame, users: ItemIds, catalogue: ItemIds, retrieved: Retrieved
) -> pd.DataFrame:
    """Join each returned item to the user's existing labeled rows, preserving retrieval rank."""
    query = np.searchsorted(users, support["user_id"].to_numpy())
    item = np.searchsorted(catalogue, support["video_id"].to_numpy())
    needed = query * len(catalogue) + item
    valid = np.flatnonzero(retrieved.ids.ravel() >= 0)
    width = retrieved.ids.shape[1]
    returned_ids = retrieved.ids.ravel()[valid]
    positions = np.searchsorted(catalogue, returned_ids)
    if (positions >= len(catalogue)).any() or not np.array_equal(
        catalogue[positions], returned_ids
    ):
        raise ValueError(
            "Candidate generator returned an item outside its indexed catalogue"
        )
    keys = (valid // width) * len(catalogue) + positions
    order = np.argsort(keys, kind="stable")
    if not len(order):
        return support.iloc[:0].assign(
            retrieval_score=0.0, retrieval_rank=0, retrieval_fallback=False
        )
    lookup = np.searchsorted(keys, needed, sorter=order).clip(max=len(order) - 1)
    matched = keys[order[lookup]] == needed
    slots = valid[order[lookup[matched]]]
    result = support.iloc[np.flatnonzero(matched)].copy()
    result["retrieval_score"] = retrieved.scores.ravel()[slots]
    result["retrieval_rank"] = slots % width + 1
    result["retrieval_fallback"] = retrieved.fallback[query[matched]]
    return result


def resolved_windows(
    exposures: pd.DataFrame, lower_ms: int, upper_ms: int
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Resolve the first observed outcome per item in an anchored day window."""
    selected = exposures.loc[
        exposures["time_ms"].between(lower_ms, upper_ms, inclusive="left")
    ]
    resolved, audit = resolve_exposure_labels(selected)
    anchor = np.maximum(
        lower_ms,
        (resolved["time_ms"].to_numpy() + CHINA_OFFSET_MS) // DAY_MS * DAY_MS
        - CHINA_OFFSET_MS,
    )
    support = (
        resolved.assign(anchor_ms=anchor)
        .sort_values([*WINDOW, "video_id", "time_ms"], kind="stable")
        .drop_duplicates([*WINDOW, "video_id"])
    )
    return support, {
        **audit,
        "repeated_item_rows_removed": len(resolved) - len(support),
    }


def build_examples(
    exposures: pd.DataFrame,
    generator: CandidateGenerator,
    lower_ms: int,
    upper_ms: int,
    width: int,
    batch_size: int,
) -> RankingExamples:
    if not lower_ms < upper_ms or width <= 0 or batch_size <= 0:
        raise ValueError(
            "Ranking needs a non-empty time window and positive retrieval and batch sizes"
        )
    support, audit = resolved_windows(exposures, lower_ms, upper_ms)
    catalogue = generator.item_ids
    eligible = support.loc[support["video_id"].isin(catalogue)]
    parts = []
    for anchor_ms, daily in eligible.groupby("anchor_ms", sort=False):
        users, starts = np.unique(daily["user_id"].to_numpy(), return_index=True)
        offsets = np.r_[starts, len(daily)]
        for start in range(0, len(users), batch_size):
            stop = min(start + batch_size, len(users))
            group = users[start:stop]
            retrieved = generator.retrieve(group, int(anchor_ms), width)
            parts.append(
                _join_retrieved(
                    daily.iloc[offsets[start] : offsets[stop]],
                    group,
                    catalogue,
                    retrieved,
                )
            )
    rows = (
        pd.concat(parts, ignore_index=True)
        if parts
        else eligible.assign(
            retrieval_score=0.0, retrieval_rank=0, retrieval_fallback=False
        )
    )
    rows["group"] = rows.groupby(WINDOW, sort=False).ngroup()
    groups = rows.groupby("group")["label"].agg(["size", "sum"])
    mixed = groups["sum"].gt(0) & groups["sum"].lt(groups["size"])
    rows["mixed"] = rows["group"].isin(groups.index[mixed])
    positives = int(support["label"].sum())
    return RankingExamples(
        rows,
        {
            **audit,
            "windows_with_resolved_labels": len(support[WINDOW].drop_duplicates()),
            "observed_rows": len(support),
            "observed_positive_rows": positives,
            "indexed_rows": len(eligible),
            "indexed_positive_rows": int(eligible["label"].sum()),
            "retrieved_labeled_rows": len(rows),
            "retrieved_positive_rows": int(rows["label"].sum()),
            "observed_positive_inclusion": float(rows["label"].sum() / positives)
            if positives
            else None,
            "windows_with_retrieved_labels": len(groups),
            "singleton_windows": int(groups["size"].eq(1).sum()),
            "all_zero_windows": int(groups["sum"].eq(0).sum()),
            "all_positive_windows": int(groups["sum"].eq(groups["size"]).sum()),
            "mixed_windows": int(mixed.sum()),
            "mixed_rows": int(groups.loc[mixed, "size"].sum()),
            "median_group_size": float(groups["size"].median())
            if len(groups)
            else None,
            "max_group_size": int(groups["size"].max()) if len(groups) else None,
            "fallback_rows": int(rows["retrieval_fallback"].sum()),
        },
    )


def _count(timeline: _Timeline, keys: ItemIds, times: ItemIds) -> ItemIds:
    start, end = timeline.bounds(keys, times)
    return end - start


class RankingFeatures:
    """Read historical features from the standard training partition only."""

    def __init__(self, training: TrainingData, catalogue: Path) -> None:
        if training.history is None:
            raise ValueError("Ranking features need standard training exposures")
        self.data = TowerData(training, catalogue)
        self.lag_ms = training.history.label_lag_ms
        raw = training.history.exposures
        events = raw.drop_duplicates(EXPOSURE_KEYS)
        self.item_exposures = self._timeline(events)
        self.item_positives = self._timeline(training.positives)
        self.item_resolved = self._timeline(
            pd.concat([training.positives, training.history.negatives])
        )
        self.pair_exposures = self._timeline(events, by_pair=True)

    def _pair(self, users: ItemIds, items: ItemIds) -> ItemIds:
        return users * (len(self.data.items) + 1) + items

    def _timeline(self, rows: pd.DataFrame, *, by_pair: bool = False) -> _Timeline:
        items = self.data.encode_items(rows["video_id"])
        ids = (
            self._pair(self.data.encode_users(rows["user_id"]), items)
            if by_pair
            else items
        )
        return _Timeline(ids, rows["time_ms"].to_numpy(dtype=np.int64), items)

    def transform(self, rows: pd.DataFrame) -> pd.DataFrame:
        users = self.data.encode_users(rows["user_id"])
        items = self.data.encode_items(rows["video_id"])
        at = rows["anchor_ms"].to_numpy(dtype=np.int64)
        user = self.data.user_inputs(users, at, history_size=0).numeric
        item_count = _count(self.item_exposures, items, at)
        positives = _count(self.item_positives, items, at - self.lag_ms)
        resolved = _count(self.item_resolved, items, at - self.lag_ms)
        pairs = _count(self.pair_exposures, self._pair(users, items), at)
        return pd.DataFrame(
            {
                "retrieval_score": rows["retrieval_score"],
                "log_retrieval_rank": np.log1p(rows["retrieval_rank"]),
                "retrieval_fallback": rows["retrieval_fallback"].astype(np.int8),
                "user_log_exposures": user[:, 0],
                "user_log_recency": user[:, 1],
                "user_has_history": user[:, 2],
                "user_log_mature_positives": user[:, 3],
                "item_log_exposures": np.log1p(item_count),
                "item_log_mature_positives": np.log1p(positives),
                "item_smoothed_positive_rate": (positives + 1) / (resolved + 2),
                "item_upload_date": self.data.item_features[items, 0],
                "item_upload_known": self.data.item_features[items, 1],
                "user_item_log_exposures": np.log1p(pairs),
                "tab": rows["tab"],
            },
            index=rows.index,
            columns=list(FEATURES),
        )
