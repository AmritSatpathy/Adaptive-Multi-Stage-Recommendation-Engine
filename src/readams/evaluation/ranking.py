"""Chronological retrieval replay, LightGBM fit and matched ranker validation."""

import json
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import faiss
import lightgbm
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.metrics import log_loss, roc_auc_score

from readams.ranking.examples import (
    FEATURES,
    RankingExamples,
    RankingFeatures,
    Retrieved,
    build_examples,
)
from readams.ranking.lightgbm_rankers import ClickRankers, RankerConfig, fit_rankers
from readams.retrieval.baselines import ItemIds, Popularity
from readams.retrieval.faiss_index import FaissIndex, ItemVectors

from .baselines import ValidationSnapshot, _sha256, load_snapshot
from .metrics import binary_rank_metrics
from .tower_replay import TowerReplay, load_tower_replay


@dataclass(frozen=True)
class RankingConfig:
    candidate_count: int = 1000
    batch_size: int = 128
    ks: tuple[int, ...] = (3, 10)
    label_lag_minutes: int = 60

    def __post_init__(self) -> None:
        values = (self.candidate_count, self.batch_size, *self.ks)
        if not self.ks or any(type(value) is not int or value <= 0 for value in values):
            raise ValueError(
                "Ranking widths, batches and metric cutoffs must be positive integers"
            )
        if len(set(self.ks)) != len(self.ks) or max(self.ks) > self.candidate_count:
            raise ValueError(
                "Metric cutoffs must be distinct and no larger than retrieval width"
            )
        if type(self.label_lag_minutes) is not int or self.label_lag_minutes < 0:
            raise ValueError("Ranking label lag must be a nonnegative integer")


def ranker_fit_bounds(
    retriever_selection_end: int,
    retriever_lag_ms: int,
    validation_start: int,
    ranker_lag_ms: int,
) -> tuple[int, int]:
    lower = retriever_selection_end + retriever_lag_ms
    upper = validation_start - ranker_lag_ms
    if lower >= upper:
        raise ValueError(
            "Retriever selection and both feedback gaps must leave a separate ranker training window"
        )
    return lower, upper


class FrozenCandidates:
    """Exact early-tower retrieval with early popularity for cold users."""

    def __init__(self, replay: TowerReplay, index: FaissIndex) -> None:
        self.replay = replay
        self.index = index
        popularity = Popularity().fit(replay.snapshot.training)
        scores = np.log1p(popularity.score(index.item_ids))
        order = np.lexsort((index.item_ids, -scores))
        self._fallback_ids = index.item_ids[order]
        self._fallback_scores = scores[order]

    @property
    def item_ids(self) -> ItemIds:
        return self.index.item_ids

    def popular(self, k: int, allowed: ItemIds | None = None) -> ItemIds:
        ids = self._fallback_ids
        if allowed is not None:
            ids = ids[np.isin(ids, allowed)]
        return ids[:k].copy()

    def retrieve(self, users: ItemIds, anchor_ms: int, width: int) -> Retrieved:
        width = min(width, len(self.index))
        encoded = self.replay.data.encode_users(users)
        warm = self.replay.loaded.trained_users[encoded]
        ids = np.broadcast_to(self._fallback_ids[:width], (len(users), width)).copy()
        scores = np.broadcast_to(
            self._fallback_scores[:width], (len(users), width)
        ).copy()
        if warm.any():
            times = np.full(int(warm.sum()), anchor_ms, dtype=np.int64)
            queries = self.replay.encode(encoded[warm], times)
            found = self.index.search(queries, width)
            ids[warm], scores[warm] = found.item_ids, found.scores
        return Retrieved(ids, scores, ~warm)


def mixed_groups(rows: pd.DataFrame) -> Iterator[ItemIds]:
    mixed = rows["mixed"].to_numpy()
    scored = np.flatnonzero(mixed)
    for positions in rows.loc[mixed].groupby("group", sort=False).indices.values():
        yield scored[positions]


def score_order(
    ids: ItemIds, upstream_order: ItemIds, scores: NDArray[np.floating]
) -> ItemIds:
    return np.lexsort((ids, upstream_order, -scores))


def evaluate_rankers(
    examples: RankingExamples,
    features: pd.DataFrame,
    models: ClickRankers,
    ks: tuple[int, ...],
    threads: int,
) -> dict[str, object]:
    rows = examples.rows
    labels = rows["label"].to_numpy(dtype=np.int64)
    ids = rows["video_id"].to_numpy(dtype=np.int64)
    upstream_order = rows["retrieval_rank"].to_numpy(dtype=np.int64)
    scores = {"retrieval": -upstream_order, **models.predict(features, threads)}
    groups = list(mixed_groups(rows))
    results = {}
    for name, model_scores in scores.items():
        measurements = {k: [] for k in ks}
        for positions in groups:
            relevant = set(ids[positions][labels[positions] == 1])
            sort = score_order(
                ids[positions], upstream_order[positions], model_scores[positions]
            )
            ranked = ids[positions[sort]]
            for k in ks:
                measurements[k].append(binary_rank_metrics(ranked, relevant, k))
        results[name] = {
            key: value
            for k, metrics in measurements.items()
            for key, value in (
                (
                    f"recall_at_{k}",
                    float(np.mean([m.recall for m in metrics])) if metrics else None,
                ),
                (
                    f"ndcg_at_{k}",
                    float(np.mean([m.ndcg for m in metrics])) if metrics else None,
                ),
            )
        }
    probabilities = scores["pointwise"]
    return {
        "support": examples.audit,
        "ranking_metrics_mixed_windows": results,
        "pointwise_on_all_retrieved_labeled_rows": {
            "rows": len(labels),
            "observed_positive_rate": float(labels.mean()) if len(labels) else None,
            "auc": float(roc_auc_score(labels, probabilities))
            if len(np.unique(labels)) == 2
            else None,
            "log_loss": float(log_loss(labels, probabilities, labels=[0, 1]))
            if len(labels)
            else None,
        },
    }


def _check_common_release(bundle: Path, early_bundle: Path) -> None:
    left, right = (
        json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for root in (bundle, early_bundle)
    )
    try:
        for field in ("target", "seed", "user_sample_fraction"):
            if left["config"][field] != right["config"][field]:
                raise ValueError(
                    "Ranking and early retrieval must use the same target and user sample"
                )
        sources = [
            {key: value["sha256"] for key, value in run["sources"].items()}
            for run in (left, right)
        ]
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError(
            "Prepared manifests are missing required release metadata"
        ) from exc
    if sources[0] != sources[1]:
        raise ValueError("Ranking and early retrieval must use the same raw release")


@contextmanager
def ranking_threads(threads: int) -> Iterator[None]:
    old_faiss = faiss.omp_get_max_threads()
    old_torch = torch.get_num_threads()
    try:
        faiss.omp_set_num_threads(threads)
        torch.set_num_threads(threads)
        yield
    finally:
        faiss.omp_set_num_threads(old_faiss)
        torch.set_num_threads(old_torch)


@dataclass(frozen=True)
class RankingReplay:
    data: ValidationSnapshot
    generator: FrozenCandidates
    items: ItemVectors
    catalogue: Path
    protocol: RankingConfig
    cutoffs_ms: dict[str, int]
    inputs_sha256: dict[str, object]

    def verify_source(self, report: dict[str, Any]) -> None:
        if (
            self.inputs_sha256 != report.get("inputs_sha256")
            or self.cutoffs_ms != report.get("cutoffs_ms")
            or self.data.target != report.get("target")
            or len(self.items.item_ids) != report.get("catalogue_items")
        ):
            raise ValueError(
                "Prepared data, checkpoint or index differs from the M6 run"
            )

    def validation_examples(self) -> Iterator[tuple[str, RankingExamples]]:
        for regime, rows in self.data.validation.items():
            yield (
                regime,
                build_examples(
                    rows,
                    self.generator,
                    self.data.training.cutoff_ms,
                    self.data.cutoffs_ms["test"],
                    self.protocol.candidate_count,
                    self.protocol.batch_size,
                ),
            )


def read_ranking_report(path: Path) -> tuple[RankingConfig, int, dict[str, Any]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(report, dict)
        or report.get("format_version") != 1
        or report.get("protocol") != "retrieved_exposure_supported_user_surface_day"
    ):
        raise ValueError("Expected an M6 ranking report")
    try:
        settings = report["config"]["ranking"]
        protocol = RankingConfig(**{**settings, "ks": tuple(settings["ks"])})
        threads = report["config"]["lightgbm"]["threads"]
    except (KeyError, TypeError) as exc:
        raise ValueError("M6 ranking report is missing replay metadata") from exc
    if type(threads) is not int or threads <= 0:
        raise ValueError("M6 ranking report requires a positive thread count")
    return protocol, threads, report


def load_ranking_replay(
    bundle: Path,
    early_bundle: Path,
    tower_run: Path,
    index_dir: Path,
    protocol: RankingConfig,
    *,
    with_validation: bool = True,
) -> RankingReplay:
    early = load_tower_replay(early_bundle, tower_run, with_validation=with_validation)
    _check_common_release(bundle, early_bundle)
    data = load_snapshot(
        bundle,
        protocol.label_lag_minutes,
        with_history=True,
        with_validation=with_validation,
    )
    early_history = early.snapshot.training.history
    assert early_history is not None and data.training.history is not None
    lower, upper = ranker_fit_bounds(
        early.snapshot.cutoffs_ms["test"],
        early_history.label_lag_ms,
        data.training.cutoff_ms,
        data.training.history.label_lag_ms,
    )
    items_path = tower_run / "items.npz"
    items = ItemVectors.load(items_path)
    item_hash = _sha256(items_path)
    index = FaissIndex.load(index_dir)
    if (
        index.config.algorithm != "flat"
        or index.config.similarity != items.similarity
        or index.source_sha256 != item_hash
        or not np.array_equal(index.item_ids, items.item_ids)
    ):
        raise ValueError(
            "Ranking requires the Flat index built from the early tower item export"
        )
    if (
        not len(index)
        or not early.snapshot.first_seen.reindex(index.item_ids)
        .lt(early.snapshot.training.cutoff_ms)
        .all()
    ):
        raise ValueError(
            "Every ranking candidate must precede the early retriever fit cutoff"
        )
    early.verify_items(items.item_ids, items.embeddings, items.similarity)
    catalogue = bundle / "catalogue_upload_dates.csv.gz"
    return RankingReplay(
        data,
        FrozenCandidates(early, index),
        items,
        catalogue,
        protocol,
        {
            "retriever_fit_end": early.snapshot.training.cutoff_ms,
            "retriever_selection_end": early.snapshot.cutoffs_ms["test"],
            "ranker_fit_start": lower,
            "ranker_fit_labels_end": upper,
            **data.cutoffs_ms,
        },
        {
            "ranking_data": {
                **data.inputs_sha256,
                catalogue.name: _sha256(catalogue),
            },
            "early_data": early.loaded.inputs_sha256,
            "checkpoint": _sha256(tower_run / "best.pt"),
            "item_vectors": item_hash,
            "index_manifest": _sha256(index_dir / "manifest.json"),
        },
    )


def run_ranking(
    bundle: Path,
    early_bundle: Path,
    tower_run: Path,
    index_dir: Path,
    output: Path,
    protocol: RankingConfig,
    config: RankerConfig,
) -> None:
    if output.exists():
        raise FileExistsError(f"Ranking output already exists: {output}")
    with ranking_threads(config.threads):
        replay = load_ranking_replay(
            bundle, early_bundle, tower_run, index_dir, protocol
        )
        data = replay.data
        assert data.training.history is not None
        features = RankingFeatures(data.training, replay.catalogue)
        train = build_examples(
            data.training.history.exposures,
            replay.generator,
            replay.cutoffs_ms["ranker_fit_start"],
            replay.cutoffs_ms["ranker_fit_labels_end"],
            protocol.candidate_count,
            protocol.batch_size,
        )
        models = fit_rankers(
            train.mixed, features.transform(train.mixed), config, max(protocol.ks)
        )

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ranking-", dir=output.parent) as temporary:
            stage = Path(temporary) / "bundle"
            stage.mkdir()
            models.save(stage)
            reloaded = ClickRankers.load(stage)
            validation = {}
            for regime, examples in replay.validation_examples():
                validation[regime] = evaluate_rankers(
                    examples,
                    features.transform(examples.rows),
                    reloaded,
                    protocol.ks,
                    config.threads,
                )
            report = {
                "format_version": 1,
                "protocol": "retrieved_exposure_supported_user_surface_day",
                "config": {"ranking": asdict(protocol), "lightgbm": asdict(config)},
                "target": data.target,
                "features": list(FEATURES),
                "cutoffs_ms": replay.cutoffs_ms,
                "inputs_sha256": replay.inputs_sha256,
                "catalogue_items": len(replay.generator.index),
                "training": train.audit,
                "trees": {
                    "pointwise": reloaded.pointwise.num_trees(),
                    "lambdamart": reloaded.lambdamart.num_trees(),
                },
                "validation": validation,
                "software": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "faiss": faiss.__version__,
                    "lightgbm": lightgbm.__version__,
                    "torch": str(torch.__version__),
                },
            }
            (stage / "report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            stage.rename(output)
