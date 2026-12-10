"""ID encoding and point-in-time features computed from exposure logs."""

import numpy as np
import pandas as pd

from .schema import CHINA_OFFSET_MS, DAY_MS, EXPOSURE_KEYS, upload_dates

ID_COLUMNS = {"user_id": "user_idx", "video_id": "item_idx"}
MODEL_FEATURE_COLUMNS = (
    "user_log_prior_exposures",
    "user_log_hours_since_exposure",
    "user_has_history",
    "item_log_prior_exposures",
    "item_log_hours_since_exposure",
    "item_has_history",
    "item_log_age_days",
    "item_age_known",
)


def fit_id_maps(train: pd.DataFrame) -> dict[str, pd.Series]:
    maps = {}
    for key, encoded in ID_COLUMNS.items():
        ids = np.sort(train[key].unique())
        maps[key] = pd.Series(
            np.arange(1, len(ids) + 1, dtype=np.int32),
            index=pd.Index(ids, name=key),
            name=encoded,
        )
    return maps


def _exposure_timeline(exposures: pd.DataFrame, key: str) -> pd.DataFrame:
    timeline = (
        exposures.groupby(["time_ms", key], sort=False)
        .size()
        .rename("prior_exposures")
        .reset_index()
    )
    timeline["prior_exposures"] = timeline.groupby(key, sort=False)[
        "prior_exposures"
    ].cumsum()
    return timeline.rename(columns={"time_ms": "last_exposure_ms"})


def _add_history(
    frame: pd.DataFrame, timeline: pd.DataFrame, key: str, prefix: str
) -> None:
    history = pd.merge_asof(
        frame[["time_ms", key]],
        timeline,
        left_on="time_ms",
        right_on="last_exposure_ms",
        by=key,
        allow_exact_matches=False,
    )
    prior = history["prior_exposures"].fillna(0).to_numpy(dtype=np.int32)
    hours = ((history["time_ms"] - history["last_exposure_ms"]) / 3_600_000).fillna(0)
    frame[f"{prefix}_prior_exposures"] = prior
    frame[f"{prefix}_log_prior_exposures"] = np.log1p(prior).astype(np.float32)
    frame[f"{prefix}_log_hours_since_exposure"] = np.log1p(hours).to_numpy(
        dtype=np.float32
    )
    frame[f"{prefix}_has_history"] = prior > 0


def add_features(
    standard: pd.DataFrame,
    random: pd.DataFrame,
    items: pd.DataFrame,
    id_maps: dict[str, pd.Series],
) -> None:
    """Annotate time-sorted frames in place using strictly earlier standard exposures."""
    upload_days = (upload_dates(items) - pd.Timestamp("1970-01-01")).dt.days
    upload_days.index = items["video_id"]
    for frame in (standard, random):
        for key, encoded in ID_COLUMNS.items():
            frame[encoded] = frame[key].map(id_maps[key]).fillna(0).astype(np.int32)
        local_days = (frame["time_ms"] + CHINA_OFFSET_MS) // DAY_MS
        age_days = local_days - frame["video_id"].map(upload_days)
        known = age_days.gt(0)
        frame["item_age_known"] = known
        frame["item_log_age_days"] = np.log1p(age_days.where(known, 0)).astype(
            np.float32
        )

    # Outcome variants of the same observable exposure should count once.
    exposures = standard[list(EXPOSURE_KEYS)].drop_duplicates()
    for key, prefix in (("user_id", "user"), ("video_id", "item")):
        timeline = _exposure_timeline(exposures, key)
        for frame in (standard, random):
            _add_history(frame, timeline, key, prefix)
