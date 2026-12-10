"""Measure a budget cascade on paired, chronological KuaiRand validation windows."""

import json
import platform
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import faiss
import lightgbm
import numpy as np
import pandas as pd
import torch

from readams.data.schema import DAY_MS
from readams.policy.cascade import BudgetCascade, CascadeRequest, CascadeTrace
from readams.policy.controller import (
    DEFAULT_RETURN_COUNT,
    POLICY_VERSION,
    PROFILES,
    BudgetController,
    Mode,
    ProfileName,
    StageCosts,
)
from readams.policy.models import ModelStages
from readams.ranking.examples import WINDOW, resolved_windows
from readams.retrieval.baselines import ItemIds
from readams.retrieval.faiss_index import FaissIndex

from .baselines import _sha256
from .metrics import RankingMetrics, binary_rank_metrics
from .ranking import load_ranking_replay, ranking_threads, read_ranking_report

_FIXED = ("fast", "balanced", "quality")
_MODES = (*_FIXED, "adaptive")
_STAGES = ("context", "controller", "retrieval", "ranking", "reranking", "fallback")


@dataclass(frozen=True)
class PolicyBenchmarkConfig:
    samples_per_regime: int = 128
    calibration_days: int = 2
    budgets_ms: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0)
    seed: int = 42

    def __post_init__(self) -> None:
        for value in (self.samples_per_regime, self.calibration_days):
            if type(value) is not int or value <= 0:
                raise ValueError(
                    "Sample count and calibration days must be positive integers"
                )
        if (
            not self.budgets_ms
            or any(not isfinite(budget) or budget <= 0 for budget in self.budgets_ms)
            or len(set(self.budgets_ms)) != len(self.budgets_ms)
        ):
            raise ValueError("Provide distinct, positive and finite budgets")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("The benchmark seed must be a nonnegative integer")


@dataclass(frozen=True)
class ReplayQuery:
    time_ms: int
    user_id: int
    tab: int
    relevant: set[int]
    observed_positives: int


@dataclass(frozen=True)
class Scenario:
    budget_ms: float
    queued_ms: float = 0
    in_flight: int = 0


def sample_windows(
    exposures: pd.DataFrame,
    catalogue: ItemIds,
    lower: int,
    split: int,
    upper: int,
    count: int,
    rng: np.random.Generator,
) -> tuple[list[ReplayQuery], list[ReplayQuery]]:
    support, _ = resolved_windows(exposures, lower, upper)
    positives = support.loc[support["label"].eq(1), [*WINDOW, "video_id"]].copy()
    positives["eligible"] = positives["video_id"].isin(catalogue)
    pools = positives.groupby(WINDOW, sort=False)["eligible"].agg(["any", "size"])
    pools = pools.loc[pools["any"]].reset_index()
    eligible = positives.loc[positives["eligible"], [*WINDOW, "video_id"]]

    def sample(pool: pd.DataFrame) -> list[ReplayQuery]:
        if pool.empty:
            raise ValueError(
                "Calibration and measurement both need windows with indexed positives"
            )
        rows = pool.iloc[
            rng.choice(len(pool), size=min(count, len(pool)), replace=False)
        ]
        matches = rows.merge(eligible, on=WINDOW, how="inner")
        return [
            ReplayQuery(
                int(anchor),
                int(user),
                int(tab),
                set(group["video_id"]),
                int(group["size"].iat[0]),
            )
            for (anchor, user, tab), group in matches.groupby(WINDOW, sort=False)
        ]

    early = pools["anchor_ms"].lt(split)
    return sample(pools.loc[early]), sample(pools.loc[~early])


def _percentiles(values: Iterable[float]) -> dict[str, float | None]:
    samples = list(values)
    if not samples:
        return dict.fromkeys(("p50", "p95", "p99"))
    return dict(
        zip(
            ("p50", "p95", "p99"),
            np.percentile(samples, (50, 95, 99)).tolist(),
            strict=True,
        )
    )


@dataclass(frozen=True)
class _Measurement:
    trace: CascadeTrace
    quality: RankingMetrics
    returned: int


def _summarize(rows: list[_Measurement], *, calibration: bool) -> dict[str, object]:
    stages = {
        stage: [m.trace.stages_ms[stage] for m in rows if stage in m.trace.stages_ms]
        for stage in _STAGES
    }
    summary = {
        "requests": len(rows),
        "ndcg_at_10": float(np.mean([m.quality.ndcg for m in rows])),
        "recall_at_10": float(np.mean([m.quality.recall for m in rows])),
        "mean_returned": float(np.mean([m.returned for m in rows])),
        "processing_latency_ms": _percentiles(m.trace.elapsed_ms for m in rows),
        "total_latency_ms": _percentiles(m.trace.total_ms for m in rows),
        "stages": {
            stage: {"calls": len(timings), "latency_ms": _percentiles(timings)}
            for stage, timings in stages.items()
        },
        "retrieval_profiles": dict(
            Counter(m.trace.retrieval_profile or "none" for m in rows)
        ),
        "ranking_profiles": dict(
            Counter(m.trace.ranking_profile or "none" for m in rows)
        ),
        "reranking_profiles": dict(
            Counter(m.trace.reranking_profile or "none" for m in rows)
        ),
        "exits": dict(Counter(m.trace.exit for m in rows)),
    }
    if not calibration:
        summary["estimated_miss_rate"] = float(
            np.mean([m.trace.estimated_miss for m in rows])
        )
        summary["actual_miss_rate"] = float(
            np.mean([m.trace.actual_miss for m in rows])
        )
    return summary


def _replay(
    cascade: BudgetCascade,
    windows: dict[str, list[ReplayQuery]],
    modes: tuple[Mode, ...],
    scenario: Scenario,
    trace: TextIO,
    rng: np.random.Generator,
    *,
    calibration: bool,
) -> dict[str, dict[Mode, list[_Measurement]]]:
    result = {}
    for regime, samples in windows.items():
        measurements: dict[Mode, list[_Measurement]] = {mode: [] for mode in modes}
        for query in samples:
            request = CascadeRequest(
                query.user_id,
                query.time_ms,
                query.tab,
                scenario.budget_ms,
                scenario.queued_ms,
                scenario.in_flight,
            )
            for position in rng.permutation(len(modes)):
                mode = modes[position]
                response = cascade.recommend(request, mode)
                quality = binary_rank_metrics(
                    response.item_ids, query.relevant, DEFAULT_RETURN_COUNT
                )
                measurements[mode].append(
                    _Measurement(response.trace, quality, len(response.item_ids))
                )
                decision = asdict(response.trace)
                if calibration:
                    for field in (
                        "estimated_total_ms",
                        "estimated_miss",
                        "actual_miss",
                    ):
                        del decision[field]
                record = {
                    "phase": "calibration" if calibration else "measurement",
                    "regime": regime,
                    "request": asdict(request),
                    "eligible_positives": len(query.relevant),
                    "observed_positives": query.observed_positives,
                    "recall_at_10": quality.recall,
                    "ndcg_at_10": quality.ndcg,
                    "returned": response.item_ids.tolist(),
                    "trace": decision,
                }
                trace.write(
                    json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                )
        result[regime] = measurements
    return result


def _calibrate(
    rows: dict[str, dict[Mode, list[_Measurement]]],
) -> tuple[dict[ProfileName, StageCosts], float]:
    costs: dict[ProfileName, StageCosts] = {}
    overhead = []
    stages = ("retrieval", "ranking", "reranking")
    for mode in _FIXED:
        traces = [
            m.trace
            for regime in rows.values()
            for m in regime[mode]
            if m.trace.exit == "reranking"
        ]
        if not traces:
            raise ValueError(
                "Calibration needs warm requests that execute all cascade stages"
            )
        estimates = [
            max(0.001, float(np.percentile([t.stages_ms[stage] for t in traces], 95)))
            for stage in stages
        ]
        costs[mode] = StageCosts(*estimates)
        overhead.append(
            float(
                np.percentile(
                    [
                        t.elapsed_ms - sum(t.stages_ms[stage] for stage in stages)
                        for t in traces
                    ],
                    95,
                )
            )
        )
    return costs, max(0.15, *overhead)


def _query_provenance(windows: dict[str, list[ReplayQuery]]) -> dict[str, object]:
    evidence = {}
    for regime, samples in windows.items():
        rows = [(q.time_ms, q.user_id, q.tab, sorted(q.relevant)) for q in samples]
        eligible = sum(len(query.relevant) for query in samples)
        observed = sum(query.observed_positives for query in samples)
        evidence[regime] = {
            "windows": len(rows),
            "eligible_positives": eligible,
            "observed_positives": observed,
            "sha256": sha256(
                json.dumps(rows, separators=(",", ":")).encode()
            ).hexdigest(),
        }
    return evidence


def run_policy_benchmark(
    bundle: Path,
    early_bundle: Path,
    tower_run: Path,
    flat_index: Path,
    hnsw_index: Path,
    ranking_run: Path,
    output: Path,
    config: PolicyBenchmarkConfig,
) -> None:
    if output.exists():
        raise FileExistsError(f"Policy benchmark output already exists: {output}")
    source_path = ranking_run / "report.json"
    model_path = ranking_run / "pointwise.txt"
    protocol, threads, source = read_ranking_report(source_path)
    with ranking_threads(threads):
        replay = load_ranking_replay(
            bundle, early_bundle, tower_run, flat_index, protocol
        )
        replay.verify_source(source)
        index = FaissIndex.load(hnsw_index)
        stages = ModelStages(
            replay, index, lightgbm.Booster(model_file=str(model_path)), threads
        )
        lower, upper = replay.cutoffs_ms["validation"], replay.cutoffs_ms["test"]
        split = lower + config.calibration_days * DAY_MS
        if not lower < split < upper:
            raise ValueError(
                "Calibration days must leave time for a separate validation measurement"
            )
        rng = np.random.default_rng(config.seed)
        calibration, measurement = {}, {}
        for regime, rows in replay.data.validation.items():
            calibration[regime], measurement[regime] = sample_windows(
                rows,
                index.item_ids,
                lower,
                split,
                upper,
                config.samples_per_regime,
                rng,
            )
        bootstrap = BudgetCascade(
            stages,
            BudgetController({mode: StageCosts(1, 1, 1) for mode in _FIXED}, 0.15),
        )
        for samples in calibration.values():
            for query in samples[:4]:
                for mode in _FIXED:
                    bootstrap.recommend(
                        CascadeRequest(query.user_id, query.time_ms, query.tab, 1000),
                        mode,
                    )

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".policy-", dir=output.parent) as temporary:
            stage = Path(temporary) / "bundle"
            stage.mkdir()
            trace_path = stage / "trace.jsonl"
            with trace_path.open("w", encoding="utf-8") as trace:
                pre = _replay(
                    bootstrap,
                    calibration,
                    _FIXED,
                    Scenario(1000),
                    trace,
                    rng,
                    calibration=True,
                )
                costs, reserve = _calibrate(pre)
                cascade = BudgetCascade(stages, BudgetController(costs, reserve))
                conditions = []
                for budget in config.budgets_ms:
                    for scenario in (
                        Scenario(budget),
                        Scenario(budget, queued_ms=0.5, in_flight=2),
                    ):
                        data = _replay(
                            cascade,
                            measurement,
                            _MODES,
                            scenario,
                            trace,
                            rng,
                            calibration=False,
                        )
                        conditions.append(
                            {
                                **asdict(scenario),
                                "regimes": {
                                    regime: {
                                        mode: _summarize(rows, calibration=False)
                                        for mode, rows in arms.items()
                                    }
                                    for regime, arms in data.items()
                                },
                            }
                        )
            report = {
                "format_version": 1,
                "policy_version": POLICY_VERSION,
                "protocol": "observed_positive_catalogue_validation_serial_replay",
                "config": asdict(config),
                "index_config": asdict(index.config),
                "profiles": [asdict(profile) for profile in PROFILES],
                "target": replay.data.target,
                "catalogue_items": len(index),
                "cutoffs_ms": {**replay.cutoffs_ms, "calibration_end": split},
                "inputs_sha256": {
                    **replay.inputs_sha256,
                    "hnsw_manifest": _sha256(hnsw_index / "manifest.json"),
                    "ranking_report": _sha256(source_path),
                    "pointwise_model": _sha256(model_path),
                },
                "trace_sha256": _sha256(trace_path),
                "calibration": {
                    "query_provenance": _query_provenance(calibration),
                    "regimes": {
                        regime: {
                            mode: _summarize(rows, calibration=True)
                            for mode, rows in arms.items()
                        }
                        for regime, arms in pre.items()
                    },
                    "costs_ms": {mode: asdict(cost) for mode, cost in costs.items()},
                    "reserve_ms": reserve,
                },
                "measurement": {
                    "query_provenance": _query_provenance(measurement),
                    "conditions": conditions,
                },
                "runtime": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "faiss": faiss.__version__,
                    "lightgbm": lightgbm.__version__,
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "torch": str(torch.__version__),
                    "threads": threads,
                },
            }
            (stage / "report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            stage.rename(output)
