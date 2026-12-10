import csv
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from readams.data.config import PreparationConfig, timestamp_ms
from readams.data.features import MODEL_FEATURE_COLUMNS
from readams.data.prepare import prepare_dataset
from readams.data.schema import (
    ITEM_FEATURES,
    ITEM_STATISTICS,
    LOG_COLUMNS,
    RANDOM_LOG,
    STANDARD_LOGS,
    USER_FEATURES,
    load_pure,
)

BASE = timestamp_ms("2022-04-20T12:00:00+08:00")


def _event(
    user: int, item: int, offset: int, *, random: int = 0, click: int = 0, like: int = 0
) -> dict[str, int]:
    return dict.fromkeys(LOG_COLUMNS, 0) | {
        "user_id": user,
        "video_id": item,
        "time_ms": BASE + offset,
        "is_rand": random,
        "is_click": click,
        "is_like": like,
        "tab": 1,
        "date": 20220420,
        "duration_ms": 8000,
        "play_time_ms": 7000,
    }


def _csv(
    path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, int | str]]
) -> None:
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def pure(tmp_path: Path) -> Path:
    first = _event(1, 3, 0, click=1)
    _csv(tmp_path / STANDARD_LOGS[0], LOG_COLUMNS, [first, _event(1, 4, 0)])
    _csv(
        tmp_path / STANDARD_LOGS[1],
        LOG_COLUMNS,
        [
            _event(1, 3, 3),
            first,
            _event(9, 7, 1, like=1),
            _event(1, 4, 1),
        ],
    )
    _csv(
        tmp_path / RANDOM_LOG,
        LOG_COLUMNS,
        [
            _event(1, 3, 1, random=1),
            _event(9, 7, 1, random=1, click=1),
            _event(9, 7, 2, random=1),
        ],
    )
    _csv(
        tmp_path / USER_FEATURES,
        ["user_id", "user_active_degree", "is_live_streamer"],
        [
            {
                "user_id": 1,
                "user_active_degree": "full_active",
                "is_live_streamer": -124,
            },
        ],
    )
    _csv(
        tmp_path / ITEM_FEATURES,
        ["video_id", "upload_dt", "visible_status", "tag"],
        [
            {
                "video_id": 3,
                "upload_dt": "2022-04-18",
                "visible_status": 1,
                "tag": "2,3",
            },
            {"video_id": 4, "upload_dt": "2022-04-20"},
        ],
    )
    _csv(
        tmp_path / ITEM_STATISTICS,
        ["video_id", "counts", "show_cnt", "play_cnt"],
        [
            {"video_id": 3, "counts": 1, "show_cnt": 9999, "play_cnt": 333},
        ],
    )
    return tmp_path


@pytest.fixture
def config() -> PreparationConfig:
    return PreparationConfig(
        target="is_click",
        validation_start="2022-04-20T12:00:00.001+08:00",
        test_start="2022-04-20T12:00:00.002+08:00",
    )


def _part(output: Path, regime: str, split: str) -> pd.DataFrame:
    return pd.read_csv(output / regime / f"{split}.csv.gz")


def test_official_layout_chronology_and_outcomes(pure, config):
    output = pure / "prepared"
    prepare_dataset(pure, output, config)
    train, validation, test = (
        _part(output, "standard", split) for split in ("train", "validation", "test")
    )
    assert train["time_ms"].tolist() == [BASE, BASE]
    assert validation["time_ms"].tolist() == [BASE + 1, BASE + 1]
    assert test["time_ms"].tolist() == [BASE + 3]
    assert train["label"].tolist() == [1, 0]
    assert _part(output, "random", "train").empty
    assert _part(output, "random", "validation")["label"].tolist() == [0, 1]
    assert _part(output, "random", "test")["time_ms"].tolist() == [BASE + 2]
    audit = json.loads((output / "manifest.json").read_text())
    assert audit["exact_duplicate_rows_removed"] == {"standard": 1, "random": 0}
    assert audit["metadata_coverage"]["standard"]["rows_without_item_metadata"] == 1
    assert audit["partitions"]["standard"]["validation"]["unknown_user_rows"] == 1


def test_point_in_time_histories_and_missing_values(pure, config):
    output = pure / "prepared"
    prepare_dataset(pure, output, config)
    train = _part(output, "standard", "train")
    assert train["user_prior_exposures"].tolist() == [0, 0]
    assert train["user_log_hours_since_exposure"].tolist() == [0, 0]
    assert train["item_age_known"].tolist() == [True, False]
    assert train["item_log_age_days"].tolist() == pytest.approx([np.log(3), 0])
    random_val = _part(output, "random", "validation")
    assert random_val["user_prior_exposures"].tolist() == [2, 0]
    assert random_val["item_prior_exposures"].tolist() == [1, 0]
    assert random_val["item_idx"].tolist() == [1, 0]
    assert random_val["user_idx"].tolist() == [1, 0]
    random_test = _part(output, "random", "test")
    assert random_test.loc[0, "user_prior_exposures"] == 1
    assert random_test.loc[0, "item_prior_exposures"] == 1
    assert random_test.loc[0, "user_idx"] == 0
    assert not random_test.loc[0, "item_age_known"]
    assert np.isfinite(
        random_test[list(MODEL_FEATURE_COLUMNS)].to_numpy(dtype=float)
    ).all()
    assert _part(output, "standard", "test").loc[0, "item_prior_exposures"] == 1


def test_features_do_not_depend_on_future_rows_or_engagement(pure, config):
    before, after = pure / "before", pure / "after"
    prepare_dataset(pure, before, config)
    later = pd.read_csv(pure / STANDARD_LOGS[1])
    later["is_click"] = 1 - later["is_click"]
    later.loc[later.time_ms > BASE, "play_time_ms"] = 100000
    later = pd.concat([later, pd.DataFrame([_event(1, 3, 20, click=1)])])
    # Changing the copied exposure creates an outcome variant with the same key.
    later.to_csv(pure / STANDARD_LOGS[1], index=False)
    stats = pd.read_csv(pure / ITEM_STATISTICS)
    stats["show_cnt"] = 0
    stats.to_csv(pure / ITEM_STATISTICS, index=False)
    prepare_dataset(pure, after, config)
    for regime, split in (
        ("standard", "train"),
        ("standard", "validation"),
        ("random", "validation"),
        ("random", "test"),
    ):
        features = list(MODEL_FEATURE_COLUMNS)
        expected = _part(before, regime, split)[features]
        actual = _part(after, regime, split)[features]
        if split == "train":
            assert len(actual) == len(expected) + 1
            actual = actual.iloc[: len(expected)]
        pd.testing.assert_frame_equal(expected, actual)


@pytest.mark.parametrize(
    ("file", "column", "bad", "message"),
    [
        (RANDOM_LOG, "is_rand", 0, "exposure regime"),
        (STANDARD_LOGS[0], "time_ms", 1650000000, "millisecond epoch"),
        (STANDARD_LOGS[0], "is_click", 8, "must be binary"),
        (STANDARD_LOGS[0], "video_id", -1, "nonnegative integers"),
        (ITEM_FEATURES, "video_id", 3, "must be unique"),
    ],
)
def test_schema_rejects_invalid_data(pure, file, column, bad, message):
    source = pd.read_csv(pure / file)
    source.loc[1, column] = bad
    source.to_csv(pure / file, index=False)
    with pytest.raises(ValueError, match=message):
        load_pure(pure)


def test_missing_required_columns(pure):
    source = pd.read_csv(pure / RANDOM_LOG).drop(columns=["long_view"])
    source.to_csv(pure / RANDOM_LOG, index=False)
    with pytest.raises(ValueError, match="missing columns long_view"):
        load_pure(pure)


def test_cli_configurable_target_and_reproducible_output(pure, config):
    output = pure / "cli"
    toml = pure / "prep.toml"
    toml.write_text(
        f'target = "is_like"\nvalidation_start = "{config.validation_start}"\n'
        f'test_start = "{config.test_start}"\n'
    )
    command = [
        sys.executable,
        "-c",
        "from readams import main; main()",
        "prepare",
        "--data-dir",
        str(pure),
        "--output-dir",
        str(output),
        "--config",
        str(toml),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert _part(output, "standard", "validation")["label"].tolist() == [1, 0]
    again = pure / "again"
    prepare_dataset(pure, again, PreparationConfig.from_toml(toml))
    for artifact in output.rglob("*"):
        if artifact.is_file():
            assert (
                artifact.read_bytes()
                == (again / artifact.relative_to(output)).read_bytes()
            )
    with pytest.raises(FileExistsError):
        prepare_dataset(pure, output, config)


def test_sampling_is_stable_across_regimes_and_changes_with_seed(config):
    config_a = replace(config, user_sample_fraction=0.25, seed=42)
    config_b = replace(config_a, seed=43)
    ordered = {user for user in range(100) if config_a.includes_user(user)}
    assert ordered == {
        user for user in reversed(range(100)) if config_a.includes_user(user)
    }
    assert 0 < len(ordered) < 100
    assert ordered != {user for user in range(100) if config_b.includes_user(user)}


def test_cutoffs_require_offsets_and_ascending_order(config):
    with pytest.raises(ValueError, match="explicit UTC offset"):
        timestamp_ms("2022-04-20T12:00:00")
    with pytest.raises(ValueError, match="must precede"):
        PreparationConfig(config.target, config.test_start, config.validation_start)
