from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from readams.data.config import timestamp_ms
from readams.ranking.examples import (
    FEATURES,
    RankingFeatures,
    Retrieved,
    build_examples,
)
from readams.retrieval.baselines import ExposureHistory, ItemIds, TrainingData

BASE = timestamp_ms("2022-04-22T00:00:00+08:00")


def _events(events: list[tuple[int, int, int, int, int]]) -> pd.DataFrame:
    rows = pd.DataFrame(
        events,
        columns=["user_id", "video_id", "time_ms", "tab", "label"],
        dtype=np.int64,
    )
    rows["time_ms"] += BASE
    return rows


class FixtureCandidates:
    item_ids = np.array([11, 22, 33, 44])

    def retrieve(self, users: ItemIds, anchor_ms: int, width: int) -> Retrieved:
        assert anchor_ms == BASE + 10
        chosen = np.array(
            [[44, 22, 11] if user == 1 else [44, 33, 22] for user in users]
        )
        return Retrieved(
            chosen[:, :width],
            np.tile([0.9, 0.8, 0.7], (len(users), 1))[:, :width],
            users != 1,
        )


def test_windows_join_only_retrieved_observed_first_exposures():
    events = _events(
        [
            (1, 11, 50, 2, 1),
            (1, 11, 11, 2, 0),
            (1, 22, 13, 2, 1),
            (1, 33, 14, 2, 1),
            (1, 55, 15, 2, 1),
            (1, 44, 16, 2, 0),
            (1, 44, 16, 2, 1),
            (1, 11, 14, 3, 1),
            (2, 33, 20, 2, 0),
            (2, 11, 21, 2, 1),
            (1, 11, 9, 2, 1),
            (1, 44, 100, 2, 1),
        ]
    )
    result = build_examples(
        events, FixtureCandidates(), BASE + 10, BASE + 100, width=3, batch_size=2
    )
    cols = [
        "user_id",
        "tab",
        "video_id",
        "label",
        "retrieval_rank",
        "retrieval_fallback",
    ]
    assert list(result.rows[cols].itertuples(index=False, name=None)) == [
        (1, 2, 11, 0, 3, False),
        (1, 2, 22, 1, 2, False),
        (1, 3, 11, 1, 3, False),
        (2, 2, 33, 0, 2, True),
    ]
    assert result.rows["time_ms"].iloc[0] == BASE + 11
    assert len(result.mixed) == 2
    assert result.audit["conflicting_keys"] == 1
    assert result.audit["repeated_item_rows_removed"] == 1
    assert result.audit["windows_with_resolved_labels"] == 3
    assert result.audit["indexed_rows"] == 6
    assert result.audit["retrieved_labeled_rows"] == 4
    assert result.audit["observed_positive_inclusion"] == pytest.approx(2 / 5)
    assert result.audit["singleton_windows"] == 2


def test_past_features_exclude_same_time_exposures_and_immature_feedback(
    tmp_path: Path,
):
    path = tmp_path / "catalogue.csv"
    pd.DataFrame(
        {"video_id": [11, 22], "upload_date": ["2022-04-21", "2022-04-22"]}
    ).to_csv(path, index=False)
    cases = [(1, 11, 5, 0, 1), (1, 11, 10, 0, 0), (1, 11, 12, 0, 0), (1, 22, 8, 0, 0)]
    future = [(1, 11, 20, 0, 1), (1, 11, 22, 0, 1), (2, 11, 23, 0, 0)]
    examples = pd.DataFrame(
        {
            "user_id": [1, 777],
            "video_id": [11, 11],
            "anchor_ms": [BASE + 20, BASE + 20],
            "retrieval_score": [0.72, 0.5],
            "retrieval_rank": [4, 5],
            "retrieval_fallback": [False, True],
            "tab": [0, 0],
            "label": [1, 0],
            "time_ms": [BASE + 29, BASE + 33],
        }
    )

    def features(values: list[tuple[int, int, int, int, int]]) -> pd.DataFrame:
        raw = _events(values)
        history = ExposureHistory(raw, raw.loc[raw["label"].eq(0)], label_lag_ms=10)
        data = TrainingData(raw.loc[raw["label"].eq(1)], BASE + 100, history)
        return RankingFeatures(data, path).transform(examples)

    result = features(cases)
    pd.testing.assert_frame_equal(result, features([*cases, *future]))
    assert tuple(result.columns) == FEATURES
    assert result["user_log_exposures"].tolist() == pytest.approx([np.log1p(4), 0])
    assert result["item_log_exposures"].tolist() == pytest.approx([np.log1p(3)] * 2)
    assert result["user_item_log_exposures"].tolist() == pytest.approx([np.log1p(3), 0])
    assert result["item_smoothed_positive_rate"].tolist() == pytest.approx([2 / 3] * 2)
    assert result["log_retrieval_rank"].iloc[0] == pytest.approx(np.log1p(4))


def test_empty_support_is_an_explicit_zero_count():
    empty = _events([(7, 77, 11, 3, 0)])
    result = build_examples(
        empty, FixtureCandidates(), BASE + 10, BASE + 100, width=3, batch_size=2
    )
    assert result.rows.empty
    assert result.mixed.empty
    assert result.audit["windows_with_resolved_labels"] == 1
    assert result.audit["retrieved_labeled_rows"] == 0
    assert result.audit["observed_positive_inclusion"] is None
