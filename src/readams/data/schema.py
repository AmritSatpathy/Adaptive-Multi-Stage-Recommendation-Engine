"""Read and validate the official KuaiRand-Pure CSVs."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import pandas as pd

STANDARD_LOGS = (
    "log_standard_4_08_to_4_21_pure.csv",
    "log_standard_4_22_to_5_08_pure.csv",
)
RANDOM_LOG = "log_random_4_22_to_5_08_pure.csv"
USER_FEATURES = "user_features_pure.csv"
ITEM_FEATURES = "video_features_basic_pure.csv"
ITEM_STATISTICS = "video_features_statistic_pure.csv"
ENTITY_IDS = ("user_id", "video_id")
EXPOSURE_KEYS = ("time_ms", *ENTITY_IDS, "tab")
BINARY_OUTCOMES = (
    "is_click",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_hate",
    "long_view",
    "is_profile_enter",
)
DURATION_OUTCOMES = ("play_time_ms", "profile_stay_time", "comment_stay_time")
LOG_COLUMNS = (
    *ENTITY_IDS,
    "date",
    "hourmin",
    "time_ms",
    *BINARY_OUTCOMES,
    *DURATION_OUTCOMES,
    "duration_ms",
    "is_rand",
    "tab",
)
CHINA_OFFSET_MS = 8 * 60 * 60 * 1000
DAY_MS = 24 * 60 * 60 * 1000


@dataclass
class RawDataset:
    standard: pd.DataFrame
    random: pd.DataFrame
    users: pd.DataFrame
    items: pd.DataFrame
    audit: dict[str, dict[str, object]]


def _read_csv(path: Path, required: tuple[str, ...]) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{path.name}: invalid CSV ({exc})") from exc
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name}: missing columns {', '.join(missing)}")
    return frame


def _unsigned_integers(
    frame: pd.DataFrame, columns: tuple[str, ...], path: Path
) -> None:
    for column in columns:
        values = frame[column]
        if (
            not pd.api.types.is_integer_dtype(values)
            or not values.between(0, 2**63 - 1).all()
        ):
            raise ValueError(f"{path.name}: {column} must contain nonnegative integers")


def _profile(path: Path, frame: pd.DataFrame) -> dict[str, object]:
    with path.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
    return {
        "sha256": checksum,
        "rows": len(frame),
        "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing": {
            key: int(value) for key, value in frame.isna().sum().items() if value
        },
    }


def _read_log(path: Path, exposure: int) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = _read_csv(path, LOG_COLUMNS)
    _unsigned_integers(frame, LOG_COLUMNS, path)
    for column in BINARY_OUTCOMES:
        if not frame[column].isin((0, 1)).all():
            raise ValueError(f"{path.name}: {column} must be binary")
    if not frame["is_rand"].eq(exposure).all():
        raise ValueError(
            f"{path.name}: is_rand disagrees with the file's exposure regime"
        )

    # Check the timestamp unit against the released recording period. Use the
    # source calendar date only for diagnostics because some rows disagree.
    time = pd.to_datetime(frame["time_ms"], unit="ms", utc=True, errors="coerce")
    if not time.between("2022-04-07", "2022-05-10").all():
        raise ValueError(
            f"{path.name}: time_ms must be a millisecond epoch in the release period"
        )
    local_day = time + pd.Timedelta(hours=8)
    audit = _profile(path, frame)
    audit["local_calendar_date_mismatches"] = int(
        (
            local_day.dt.year * 10000 + local_day.dt.month * 100 + local_day.dt.day
            != frame["date"]
        ).sum()
    )
    # Keep the known release columns, including diagnostic context and outcomes.
    log = frame[list(LOG_COLUMNS)]
    audit["exact_duplicate_rows"] = int(log.duplicated().sum())
    return log, audit


def _read_side(
    path: Path, key: str, *required: str
) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = _read_csv(path, (key, *required))
    _unsigned_integers(frame, (key,), path)
    if not frame[key].is_unique:
        raise ValueError(f"{path.name}: {key} must be unique")
    return frame, _profile(path, frame)


def load_pure(root: Path) -> RawDataset:
    """Load the archive's data directory and collect schema diagnostics."""
    audit: dict[str, dict[str, object]] = {}
    standard_logs = []
    for name in STANDARD_LOGS:
        log, audit[name] = _read_log(root / name, exposure=0)
        standard_logs.append(log)
    random, audit[RANDOM_LOG] = _read_log(root / RANDOM_LOG, exposure=1)
    users, audit[USER_FEATURES] = _read_side(
        root / USER_FEATURES, "user_id", "user_active_degree"
    )
    audit[USER_FEATURES]["live_streamer_sentinel_neg124"] = (
        int(users["is_live_streamer"].eq(-124).sum())
        if "is_live_streamer" in users
        else None
    )
    items, audit[ITEM_FEATURES] = _read_side(
        root / ITEM_FEATURES, "video_id", "upload_dt"
    )
    audit[ITEM_FEATURES]["unparseable_upload_dates"] = int(
        (items["upload_dt"].notna() & upload_dates(items).isna()).sum()
    )
    _, audit[ITEM_STATISTICS] = _read_side(
        root / ITEM_STATISTICS, "video_id", "counts", "show_cnt", "play_cnt"
    )
    return RawDataset(
        pd.concat(standard_logs, ignore_index=True), random, users, items, audit
    )


def upload_dates(items: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(items["upload_dt"], format="%Y-%m-%d", errors="coerce")
