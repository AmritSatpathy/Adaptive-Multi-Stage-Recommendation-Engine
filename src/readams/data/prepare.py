"""Prepare and publish a versioned, reproducible KuaiRand-Pure data bundle."""

import json
import platform
from dataclasses import asdict
from gzip import GzipFile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .config import PreparationConfig
from .features import MODEL_FEATURE_COLUMNS, add_features, fit_id_maps
from .schema import ENTITY_IDS, EXPOSURE_KEYS, load_pure, upload_dates


def chronological_partitions(
    frame: pd.DataFrame, config: PreparationConfig
) -> dict[str, pd.DataFrame]:
    """Slice a time-sorted log into half-open time intervals, keeping ties together."""
    validation, test = frame["time_ms"].searchsorted(
        [config.validation_ms, config.test_ms]
    )
    return {
        "train": frame.iloc[:validation],
        "validation": frame.iloc[validation:test],
        "test": frame.iloc[test:],
    }


def _prepare_log(
    frame: pd.DataFrame, config: PreparationConfig
) -> tuple[pd.DataFrame, int]:
    unique = frame.drop_duplicates()
    removed = len(frame) - len(unique)
    if config.user_sample_fraction < 1:
        user_ids = unique["user_id"].unique()
        sampled = [user for user in user_ids if config.includes_user(user)]
        unique = unique.loc[unique["user_id"].isin(sampled)]
    return unique.sort_values("time_ms", kind="stable", ignore_index=True), removed


def _describe_partition(frame: pd.DataFrame) -> dict[str, object]:
    contexts = frame.groupby("tab")["label"].agg(["size", "sum"])
    return {
        "rows": len(frame),
        "first_ms": int(frame["time_ms"].iloc[0]) if len(frame) else None,
        "last_ms": int(frame["time_ms"].iloc[-1]) if len(frame) else None,
        "users": frame["user_id"].nunique(),
        "items": frame["video_id"].nunique(),
        "positives": int(frame["label"].sum()),
        "positive_rate": float(frame["label"].mean()) if len(frame) else None,
        "unknown_user_rows": int(frame["user_idx"].eq(0).sum()),
        "unknown_item_rows": int(frame["item_idx"].eq(0).sum()),
        "user_without_history_rows": int((~frame["user_has_history"]).sum()),
        "item_without_history_rows": int((~frame["item_has_history"]).sum()),
        "missing_item_age_rows": int((~frame["item_age_known"]).sum()),
        "repeated_exposure_key_rows": int(
            frame.duplicated(subset=list(EXPOSURE_KEYS)).sum()
        ),
        "by_tab": {
            str(tab): {"rows": int(count), "positives": int(positives)}
            for tab, count, positives in contexts.itertuples()
        },
    }


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    with (
        path.open("wb") as target,
        GzipFile(
            filename="", fileobj=target, mode="wb", compresslevel=1, mtime=0
        ) as compressed,
    ):
        frame.to_csv(compressed, index=False, lineterminator="\n")


def prepare_dataset(
    data_dir: Path, output_dir: Path, config: PreparationConfig
) -> None:
    """Prepare both exposure regimes and publish the bundle after a successful run."""
    if output_dir.exists():
        raise FileExistsError(f"Preparation output already exists: {output_dir}")
    dataset = load_pure(data_dir)
    standard, standard_duplicates = _prepare_log(dataset.standard, config)
    random, random_duplicates = _prepare_log(dataset.random, config)
    users, items, audit = dataset.users, dataset.items, dataset.audit
    del dataset
    initial_partitions = chronological_partitions(standard, config)
    if any(part.empty for part in initial_partitions.values()):
        raise ValueError(
            "All standard splits need rows. Check cutoffs and the user sample."
        )
    id_maps = fit_id_maps(initial_partitions["train"])
    del initial_partitions

    side_coverage = {}
    for regime, frame in (("standard", standard), ("random", random)):
        side_coverage[regime] = {
            "rows_without_user_metadata": int(
                (~frame["user_id"].isin(users["user_id"])).sum()
            ),
            "rows_without_item_metadata": int(
                (~frame["video_id"].isin(items["video_id"])).sum()
            ),
        }
        frame["label"] = frame[config.target].astype(np.int8)
    add_features(standard, random, items, id_maps)

    partition_audit: dict[str, dict[str, dict[str, object]]] = {}
    manifest: dict[str, object] = {
        "format_version": 1,
        "config": asdict(config),
        "cutoffs_ms": {"validation": config.validation_ms, "test": config.test_ms},
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "sources": audit,
        "exact_duplicate_rows_removed": {
            "standard": standard_duplicates,
            "random": random_duplicates,
        },
        "metadata_coverage": side_coverage,
        "vocab_sizes_including_unknown": {
            key: len(id_maps[key]) + 1 for key in ENTITY_IDS
        },
        "model_feature_columns": list(MODEL_FEATURE_COLUMNS),
        "partitions": partition_audit,
    }
    catalogue = pd.DataFrame(
        {
            "video_id": items["video_id"],
            "upload_date": upload_dates(items).dt.strftime("%Y-%m-%d"),
        }
    ).sort_values("video_id")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output_dir.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        for regime, frame in (("standard", standard), ("random", random)):
            (bundle / regime).mkdir()
            partitions = chronological_partitions(frame, config)
            partition_audit[regime] = {
                split: _describe_partition(part) for split, part in partitions.items()
            }
            for split, part in partitions.items():
                _write_csv(part, bundle / regime / f"{split}.csv.gz")
        for key, mapping in id_maps.items():
            _write_csv(mapping.reset_index(), bundle / f"{key}_map.csv.gz")
        _write_csv(catalogue, bundle / "catalogue_upload_dates.csv.gz")
        (bundle / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        bundle.rename(output_dir)
