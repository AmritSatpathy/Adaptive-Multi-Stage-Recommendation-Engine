"""Shared full-catalogue validation for the first retrieval baselines."""

import json
import platform
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from readams.data.schema import CHINA_OFFSET_MS, DAY_MS, EXPOSURE_KEYS
from readams.retrieval.baselines import (
    BatchedRanker,
    ExposureHistory,
    ItemItemCF,
    Popularity,
    RandomRecommender,
    Ranker,
    Recommender,
    Request,
    TrainingData,
)
from readams.retrieval.factorization import (
    BPR,
    ALSConfig,
    BPRConfig,
    ImplicitALS,
)

from .metrics import RankingMetrics, binary_rank_metrics

DEFAULT_SEEDS = (42, 123, 2024)
DEFAULT_LABEL_LAG_MINUTES = 60
REGIMES = ("standard", "random")
COHORTS = ("cold_user", "train_seen_without_positive", "train_positive")


@dataclass(frozen=True)
class BaselineConfig:
    k: int = 10
    half_life_days: float = 3.0
    neighbors: int = 100
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    label_lag_minutes: int = DEFAULT_LABEL_LAG_MINUTES

    def __post_init__(self) -> None:
        if type(self.k) is not int or self.k <= 0:
            raise ValueError("k must be a positive integer")
        if type(self.label_lag_minutes) is not int or self.label_lag_minutes < 0:
            raise ValueError("label_lag_minutes must be a nonnegative integer")
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or any(
                type(seed) is not int or not 0 <= seed < 2**64 for seed in self.seeds
            )
        ):
            raise ValueError("Specify distinct nonnegative 64-bit seeds")


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _read_partition(path: Path, regime: int, lower: int, upper: int) -> pd.DataFrame:
    columns = (*EXPOSURE_KEYS, "is_rand", "label")
    rows = pd.read_csv(
        path, usecols=list(columns), dtype=dict.fromkeys(columns, "int64")
    )
    if not rows["is_rand"].eq(regime).all() or not rows["label"].isin((0, 1)).all():
        raise ValueError(f"Invalid exposure regime or binary label in {path}")
    if not rows["time_ms"].between(lower, upper, inclusive="left").all():
        raise ValueError(f"Rows outside the declared time interval in {path}")
    if rows[["user_id", "video_id"]].lt(0).any().any():
        raise ValueError(f"Negative raw ID in {path}")
    return rows


def resolve_exposure_labels(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Collapse agreeing exposure variants and drop keys with contradictory labels."""
    keys = list(EXPOSURE_KEYS)
    labelled = rows.drop_duplicates([*keys, "label"])
    conflict = labelled.duplicated(keys, keep=False)
    return labelled.loc[~conflict], {
        "input_rows": len(rows),
        "collapsed_repeated_label_rows": len(rows) - len(labelled),
        "conflicting_keys": int(conflict.sum()) // 2,
        "resolved_rows": int((~conflict).sum()),
    }


@dataclass
class _Summary:
    queries: int = 0
    candidate_pairs: int = 0
    queries_with_observed_positives: int = 0
    scored_queries: int = 0
    scored_candidate_pairs: int = 0
    observed_positive_items: int = 0
    eligible_positive_items: int = 0
    cold_item_positives: int = 0
    eligible_cold_item_positives: int = 0
    metrics: dict[str, RankingMetrics] = field(default_factory=dict)

    def add_query(
        self,
        candidate_count: int,
        relevant: set[int],
        eligible: set[int],
        training_items: set[int],
    ) -> None:
        self.queries += 1
        self.candidate_pairs += candidate_count
        self.queries_with_observed_positives += bool(relevant)
        self.scored_queries += bool(eligible)
        self.scored_candidate_pairs += candidate_count if eligible else 0
        self.observed_positive_items += len(relevant)
        self.eligible_positive_items += len(eligible)
        self.cold_item_positives += len(relevant - training_items)
        self.eligible_cold_item_positives += len(eligible - training_items)

    def add_metrics(self, model: str, metrics: RankingMetrics) -> None:
        total = self.metrics.get(model, RankingMetrics(0.0, 0.0))
        self.metrics[model] = RankingMetrics(
            total.recall + metrics.recall, total.ndcg + metrics.ndcg
        )

    def report(self, models: Mapping[str, Ranker]) -> dict[str, object]:
        result = asdict(self)
        result["metrics"] = {
            model: {
                "recall_at_k": self.metrics[model].recall / self.scored_queries,
                "ndcg_at_k": self.metrics[model].ndcg / self.scored_queries,
            }
            if self.scored_queries
            else {"recall_at_k": None, "ndcg_at_k": None}
            for model in models
        }
        result["ineligible_positive_items"] = (
            self.observed_positive_items - self.eligible_positive_items
        )
        result["queries_without_eligible_positives"] = (
            self.queries - self.scored_queries
        )
        return result


def _local_day(rows: pd.DataFrame) -> pd.Series:
    return (rows["time_ms"] + CHINA_OFFSET_MS) // DAY_MS


def _evaluate_regime(
    rows: pd.DataFrame,
    first_seen: pd.Series,
    training_users: set[int],
    training_items: set[int],
    positive_users: set[int],
    cutoff: int,
    k: int,
    models: Mapping[str, Ranker],
) -> dict[str, object]:
    resolved, label_audit = resolve_exposure_labels(rows)
    positives = resolved.loc[resolved["label"].eq(1)].assign(day=_local_day)
    truth = positives.groupby(["day", "user_id"])["video_id"].agg(set).to_dict()
    overall = _Summary()
    cohorts = {name: _Summary() for name in COHORTS}
    days: list[dict[str, int]] = []

    for day, daily in rows.groupby(_local_day(rows)):
        as_of = max(cutoff, int(day) * DAY_MS - CHINA_OFFSET_MS)
        candidates = first_seen.index[first_seen.lt(as_of)].to_numpy(dtype=np.int64)
        eligible_items = set(candidates.tolist())
        users = np.sort(daily["user_id"].unique())
        daily_rankings = {
            name: model.recommend(Request(0, as_of), candidates, k)
            for name, model in models.items()
            if isinstance(model, Popularity)
        }
        scored: list[tuple[int, set[int], _Summary]] = []
        for user in users.tolist():
            cohort = "cold_user"
            if user in training_users:
                cohort = (
                    "train_positive"
                    if user in positive_users
                    else "train_seen_without_positive"
                )
            relevant = truth.get((day, user), set())
            eligible = relevant & eligible_items
            summaries = (overall, cohorts[cohort])
            for summary in summaries:
                summary.add_query(len(candidates), relevant, eligible, training_items)
            if eligible:
                scored.append((user, eligible, cohorts[cohort]))

        for start in range(0, len(scored), 128):
            batch = scored[start : start + 128]
            batch_users = np.array([user for user, _, _ in batch], dtype=np.int64)
            for name, model in models.items():
                if isinstance(model, BatchedRanker):
                    recommendations = model.recommend_batch(
                        batch_users, candidates, k, time_ms=as_of
                    )
                elif name in daily_rankings:
                    recommendations = [daily_rankings[name]] * len(batch)
                else:
                    recommendations = [
                        model.recommend(Request(user, as_of), candidates, k)
                        for user, _, _ in batch
                    ]
                for recommended, (_, eligible, cohort_summary) in zip(
                    recommendations, batch, strict=True
                ):
                    metrics = binary_rank_metrics(recommended, eligible, k)
                    overall.add_metrics(name, metrics)
                    cohort_summary.add_metrics(name, metrics)
        days.append(
            {
                "anchor_ms": as_of,
                "eligible_candidates": len(candidates),
                "queries": len(users),
                "scored_queries": len(scored),
            }
        )

    return {
        "label_audit": label_audit,
        "overall": overall.report(models),
        "cohorts": {name: summary.report(models) for name, summary in cohorts.items()},
        "days": days,
    }


def evaluate_baselines(bundle: Path, config: BaselineConfig) -> dict[str, object]:
    """Fit standard training only and compare on the untouched validation partitions."""
    return _evaluate(bundle, config)


def evaluate_factorization(
    bundle: Path, config: BaselineConfig, als: ALSConfig, bpr: BPRConfig
) -> dict[str, object]:
    """Compare factor models and BPR negative sources against the matched baselines."""
    factors: dict[str, ImplicitALS | BPR] = {}
    for seed in config.seeds:
        factors[f"implicit_als_{seed}"] = ImplicitALS(als, seed)
        factors[f"bpr_exposed_{seed}"] = BPR("exposed", bpr, seed)
        factors[f"bpr_unobserved_{seed}"] = BPR("unobserved", bpr, seed)
    report = _evaluate(bundle, config, factors)
    report["factorization"] = {
        "als_config": asdict(als),
        "bpr_config": asdict(bpr),
        "model_training": {
            name: {
                **model.fit_counts,
                **(
                    {
                        "negative_source": model.source,
                        "positive_anchors": model.anchors,
                        "pairs_per_epoch": model.pairs_per_epoch,
                    }
                    if isinstance(model, BPR)
                    else {}
                ),
            }
            for name, model in factors.items()
        },
    }
    return report


def _evaluate(
    bundle: Path,
    config: BaselineConfig,
    factors: dict[str, ImplicitALS | BPR] | None = None,
) -> dict[str, object]:
    models: dict[str, Recommender] = {
        "popularity": Popularity(),
        "decayed_popularity": Popularity(half_life_days=config.half_life_days),
        "item_item_cf": ItemItemCF(neighbors=config.neighbors),
    }
    for seed in config.seeds:
        models[f"random_{seed}"] = RandomRecommender(seed)
    if factors is not None:
        models.update(factors)

    snapshot = load_snapshot(
        bundle, config.label_lag_minutes, with_history=factors is not None
    )
    for model in models.values():
        model.fit(snapshot.training)

    return {
        "format_version": 1,
        "protocol": "full_catalogue_user_day",
        "config": asdict(config),
        "target": snapshot.target,
        "cutoffs_ms": snapshot.cutoffs_ms,
        "inputs_sha256": snapshot.inputs_sha256,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "training": snapshot.training_audit,
        "validation": snapshot.evaluate(models, config.k),
    }


@dataclass(frozen=True)
class ValidationSnapshot:
    training: TrainingData
    validation: dict[str, pd.DataFrame]
    first_seen: pd.Series
    training_users: set[int]
    training_items: set[int]
    positive_users: set[int]
    target: str
    cutoffs_ms: dict[str, int]
    inputs_sha256: dict[str, str]
    training_audit: dict[str, int]

    def evaluate(
        self, models: Mapping[str, Ranker], k: int, regimes: tuple[str, ...] = REGIMES
    ) -> dict[str, dict[str, object]]:
        return {
            regime: _evaluate_regime(
                self.validation[regime],
                self.first_seen,
                self.training_users,
                self.training_items,
                self.positive_users,
                self.training.cutoff_ms,
                k,
                models,
            )
            for regime in regimes
        }


def load_snapshot(
    bundle: Path, lag_minutes: int, *, with_history: bool, with_validation: bool = True
) -> ValidationSnapshot:
    """Load training and fingerprint the bundle, optionally decoding validation rows."""
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format_version") != 1:
        raise ValueError("Baseline evaluation requires a version 1 preparation bundle")
    try:
        cutoff = manifest["cutoffs_ms"]["validation"]
        test_start = manifest["cutoffs_ms"]["test"]
        target = manifest["config"]["target"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Preparation manifest is missing evaluation metadata") from exc
    if (
        type(cutoff) is not int
        or type(test_start) is not int
        or not 0 < cutoff < test_start
    ):
        raise ValueError("Preparation manifest has invalid evaluation cutoffs")

    train_path = bundle / "standard" / "train.csv.gz"
    train = _read_partition(train_path, regime=0, lower=0, upper=cutoff)
    if train.empty:
        raise ValueError("Standard training partition is empty")
    validation_paths = {
        regime: bundle / regime / "validation.csv.gz" for regime in REGIMES
    }
    validation = {
        regime: _read_partition(path, exposure, cutoff, test_start)
        for exposure, (regime, path) in enumerate(validation_paths.items())
        if with_validation
    }
    lag_ms = lag_minutes * 60_000
    label_cutoff = cutoff - lag_ms
    resolved, train_audit = resolve_exposure_labels(
        train.loc[train["time_ms"].lt(label_cutoff)]
    )
    history = (
        ExposureHistory(train, resolved.loc[resolved["label"].eq(0)], lag_ms)
        if with_history
        else None
    )
    training = TrainingData(resolved.loc[resolved["label"].eq(1)], cutoff, history)
    training_users = set(train["user_id"].unique().tolist())
    training_items = set(train["video_id"].unique().tolist())
    positive_users = set(training.positives["user_id"].unique().tolist())
    # Only standard exposure identities and timestamps determine catalogue admission.
    exposure_columns = ["video_id", "time_ms"]
    available = train[exposure_columns]
    if with_validation:
        available = pd.concat([available, validation["standard"][exposure_columns]])
    first_seen = available.groupby("video_id")["time_ms"].min()

    return ValidationSnapshot(
        training=training,
        validation=validation,
        first_seen=first_seen,
        training_users=training_users,
        training_items=training_items,
        positive_users=positive_users,
        target=target,
        cutoffs_ms={"validation": cutoff, "test": test_start},
        inputs_sha256={
            path.relative_to(bundle).as_posix(): _sha256(path)
            for path in (manifest_path, train_path, *validation_paths.values())
        },
        training_audit={
            **train_audit,
            "partition_rows": len(train),
            "label_cutoff_ms": label_cutoff,
            "rows_in_label_gap": len(train) - train_audit["input_rows"],
            "exposed_users": len(training_users),
            "exposed_items": len(training_items),
            "positive_rows": len(training.positives),
            "positive_users": len(positive_users),
            "positive_items": training.positives["video_id"].nunique(),
        },
    )
