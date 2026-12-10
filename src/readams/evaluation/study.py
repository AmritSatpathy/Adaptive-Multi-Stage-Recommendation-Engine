"""Validation selection and a separate, frozen final offline replay."""

import json
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import faiss
import lightgbm
import numpy as np
import pandas as pd
import torch

from readams.data.schema import EXPOSURE_KEYS
from readams.policy.cascade import (
    BudgetCascade,
    Candidates,
    CascadeRequest,
    UserContext,
)
from readams.policy.controller import (
    DEFAULT_RETURN_COUNT,
    POLICY_VERSION,
    PROFILES,
    BudgetController,
    StageCosts,
)
from readams.policy.models import ModelStages
from readams.reranking.mmr import exposure_novelty
from readams.retrieval.faiss_index import FaissIndex

from .baselines import DEFAULT_SEEDS, REGIMES, _read_partition, _sha256
from .offline_metrics import pareto_frontier
from .ranking import (
    RankingReplay,
    load_ranking_replay,
    ranking_threads,
    read_ranking_report,
)
from .study_plot import save_frontier
from .study_results import SlateMeasures, StudyRow, compare, summarize
from .study_samples import StudyQuery, study_queries

STUDY_VERSION = 1
_FIXED = ("fast", "balanced", "quality")
_VALIDATION_MODES = (*_FIXED, "adaptive")
_ABLATIONS = ("retrieval_only", "pointwise", "mmr")
_PROTOCOLS = ("catalogue", "logged_mixed", "sampled_unobserved")


@dataclass(frozen=True)
class StudyConfig:
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    budgets_ms: tuple[float, ...] = (8.0, 16.0, 32.0)
    samples_per_regime: int = 256
    sampled_alternatives: int = 100
    bootstrap_draws: int = 1000

    def __post_init__(self) -> None:
        if (
            len(self.seeds) < 2
            or len(set(self.seeds)) != len(self.seeds)
            or any(
                type(seed) is not int or not 0 <= seed < 2**64 for seed in self.seeds
            )
        ):
            raise ValueError(
                "Provide at least two distinct unsigned 64-bit workload seeds"
            )
        if (
            not self.budgets_ms
            or len(set(self.budgets_ms)) != len(self.budgets_ms)
            or any(not isfinite(budget) or budget <= 0 for budget in self.budgets_ms)
        ):
            raise ValueError("Provide distinct positive finite study budgets")
        if any(
            type(value) is not int or value <= 0
            for value in (
                self.samples_per_regime,
                self.sampled_alternatives,
                self.bootstrap_draws,
            )
        ):
            raise ValueError(
                "Samples, sampled alternatives and bootstrap draws must be positive integers"
            )


@dataclass(frozen=True)
class StudyInputs:
    bundle: Path
    early_bundle: Path
    tower_run: Path
    flat_index: Path
    hnsw_index: Path
    ranking_run: Path
    policy_run: Path


@dataclass(frozen=True)
class _ModelBundle:
    replay: RankingReplay
    stages: ModelStages
    cascade: BudgetCascade
    hashes: dict[str, object]
    validation_start: int
    runtime: dict[str, object]


@contextmanager
def _open_models(inputs: StudyInputs) -> Iterator[_ModelBundle]:
    rank_path = inputs.ranking_run / "report.json"
    model_path = inputs.ranking_run / "pointwise.txt"
    policy_path = inputs.policy_run / "report.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if (
        policy.get("format_version") != 1
        or policy.get("policy_version") != POLICY_VERSION
        or policy.get("profiles") != [asdict(p) for p in PROFILES]
    ):
        raise ValueError(
            "Expected a compatible M8 calibration report and policy profiles"
        )
    protocol, threads, source = read_ranking_report(rank_path)
    with ranking_threads(threads):
        replay = load_ranking_replay(
            inputs.bundle,
            inputs.early_bundle,
            inputs.tower_run,
            inputs.flat_index,
            protocol,
        )
        replay.verify_source(source)
        index = FaissIndex.load(inputs.hnsw_index)
        hashes = {
            **replay.inputs_sha256,
            "hnsw_manifest": _sha256(inputs.hnsw_index / "manifest.json"),
            "ranking_report": _sha256(rank_path),
            "pointwise_model": _sha256(model_path),
        }
        cutoffs = policy.get("cutoffs_ms", {})
        lower = cutoffs.get("calibration_end")
        if (
            hashes != policy.get("inputs_sha256")
            or {key: cutoffs.get(key) for key in replay.cutoffs_ms} != replay.cutoffs_ms
            or type(lower) is not int
            or not replay.cutoffs_ms["validation"] < lower < replay.cutoffs_ms["test"]
            or policy["runtime"]["threads"] != threads
        ):
            raise ValueError("M8 calibration is incompatible with the study inputs")
        controller = BudgetController(
            {
                name: StageCosts(**cost)
                for name, cost in policy["calibration"]["costs_ms"].items()
            },
            policy["calibration"]["reserve_ms"],
        )
        stages = ModelStages(
            replay, index, lightgbm.Booster(model_file=str(model_path)), threads
        )
        yield _ModelBundle(
            replay,
            stages,
            BudgetCascade(stages, controller),
            {**hashes, "m8_report": _sha256(policy_path)},
            lower,
            {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "torch": str(torch.__version__),
                "lightgbm": lightgbm.__version__,
                "faiss": faiss.__version__,
                "threads": threads,
                "calibration_runtime": policy["runtime"],
            },
        )


def _history(user: UserContext) -> str:
    if not user.warm:
        return "cold_user"
    return "warm_1_to_4" if user.prior_exposures < 5 else "warm_5_plus"


def _request(query: StudyQuery, budget: float, candidates=None) -> CascadeRequest:
    return CascadeRequest(
        query.user_id, query.time_ms, query.tab, budget, allowed_item_ids=candidates
    )


def _diagnostic_lists(
    models: _ModelBundle, request: CascadeRequest, user: UserContext
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stages = models.stages
    k, profile = DEFAULT_RETURN_COUNT, PROFILES[-1]
    if not user.warm:
        ids = stages.fallback(request, k)
        return ids, ids, ids
    pool = request.allowed_item_ids
    if pool is None:
        retrieved = stages.retrieve(request, user, profile)
    else:
        vector = stages.tower.encode(
            np.array([user.encoded_user]), np.array([request.time_ms])
        )
        result = models.replay.generator.index.search(
            vector, len(pool), allowed_item_ids=pool
        )
        raw_ids, scores = result.item_ids[0], result.scores[0].astype(np.float64)
        order = np.lexsort((raw_ids, -scores))
        retrieved = Candidates(raw_ids[order], scores[order])
    if not len(retrieved.ids):
        ids = stages.fallback(request, k)
        return ids, ids, ids
    ranked = stages.rank(request, retrieved, profile.rank)
    return retrieved.ids[:k], ranked.ids[:k], stages.rerank(ranked, profile.rerank, k)


def _archive(
    file: TextIO,
    row: StudyRow,
    regime: str,
    protocol: str,
    arm: str,
    budget: float | None = None,
) -> None:
    query = row.query
    record = {
        "regime": regime,
        "protocol": protocol,
        "arm": arm,
        "budget_ms": budget,
        "seed": query.seed,
        "time_ms": query.time_ms,
        "user_id": query.user_id,
        "tab": query.tab,
        "history": row.history,
        "index_cohort": query.index_cohort,
        "observed_positives": query.observed_positives,
        "relevant": sorted(query.relevant),
        "known_negative_count": len(query.logged_negatives),
        "candidates": row.candidates.tolist() if row.candidates is not None else None,
        "returned": row.ids.tolist(),
        "quality_at_10": row.quality._asdict(),
        "diversity": row.diversity,
        "novelty_bits": row.novelty,
        "trace": asdict(row.trace) if row.trace is not None else None,
    }
    file.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def _point(summary: dict) -> tuple[float, float]:
    return summary["all"]["latency_ms"]["p95"], summary["all"]["quality_at_10"]["ndcg"]


def select_fixed(standard: dict[str, dict], budget: float) -> str | None:
    feasible = [arm for arm in _FIXED if _point(standard[arm])[0] <= budget]
    return (
        min(
            feasible,
            key=lambda arm: (-_point(standard[arm])[1], _point(standard[arm])[0], arm),
        )
        if feasible
        else None
    )


def _frontiers(conditions: list[dict]) -> dict[str, dict]:
    result = {}
    for regime in REGIMES:
        summaries = {
            f"{condition['budget_ms']:g}ms/{arm}": summary
            for condition in conditions
            for arm, summary in condition["regimes"][regime]["arms"].items()
        }
        points = {name: _point(summary) for name, summary in summaries.items()}
        result[regime] = {
            "points": {
                name: {"latency_p95_ms": value[0], "ndcg_at_10": value[1]}
                for name, value in points.items()
            },
            "nondominated": pareto_frontier(points),
        }
    return result


def _evaluate(
    models: _ModelBundle,
    partitions: dict[str, pd.DataFrame],
    lower: int,
    upper: int,
    config: StudyConfig,
    trace: TextIO,
    selection: list[str | None] | None,
) -> dict[str, object]:
    catalogue = models.stages.index.item_ids
    history = models.replay.data.training.history
    assert history is not None
    counts = (
        history.exposures.drop_duplicates(EXPOSURE_KEYS)["video_id"]
        .value_counts()
        .reindex(catalogue, fill_value=0)
        .to_numpy(dtype=np.int64)
    )
    measures = SlateMeasures(
        models.replay.items, exposure_novelty(counts), DEFAULT_RETURN_COUNT
    )
    queries, support = {}, {}
    for regime, rows in partitions.items():
        queries[regime], support[regime] = study_queries(
            rows,
            catalogue,
            lower,
            upper,
            config.seeds,
            config.samples_per_regime,
        )

    # Warm models with validation inputs in both phases, outside timed trials.
    warmup = (
        models.replay.data.validation["standard"].drop_duplicates("user_id").head(8)
    )
    for row in warmup.itertuples(index=False):
        request = CascadeRequest(int(row.user_id), int(row.time_ms), int(row.tab), 1000)
        models.cascade.recommend(request, "quality")

    conditions = []
    for budget_index, budget in enumerate(config.budgets_ms):
        fixed = None if selection is None else selection[budget_index]
        modes = (
            _VALIDATION_MODES
            if selection is None
            else (("adaptive", fixed) if fixed is not None else ("adaptive",))
        )
        raw = {}
        for regime, samples in queries.items():
            arm_rows = {arm: [] for arm in modes}
            for seed in config.seeds:
                rng = np.random.default_rng([seed, budget_index])
                for query in (item for item in samples if item.seed == seed):
                    request = _request(query, budget)
                    for index in rng.permutation(len(modes)):
                        arm = modes[index]
                        outcome = models.cascade.recommend(request, arm)
                        prior = outcome.trace.prior_exposures
                        cohort = _history(
                            UserContext(int(outcome.trace.warm_user), prior)
                        )
                        row = measures.measure(
                            query, cohort, outcome.item_ids, trace=outcome.trace
                        )
                        arm_rows[arm].append(row)
                        _archive(trace, row, regime, "catalogue_budget", arm, budget)
            raw[regime] = arm_rows
        summaries = {
            regime: {
                arm: summarize(rows, len(catalogue), config.seeds)
                for arm, rows in arms.items()
            }
            for regime, arms in raw.items()
        }
        if selection is None:
            fixed = select_fixed(summaries["standard"], budget)
        conditions.append(
            {
                "budget_ms": budget,
                "selected_fixed": fixed,
                "regimes": {
                    regime: {
                        "arms": summaries[regime],
                        "adaptive_minus_selected": compare(
                            arms["adaptive"], arms[fixed], config.bootstrap_draws
                        )
                        if fixed
                        else None,
                    }
                    for regime, arms in raw.items()
                },
            }
        )

    diagnostics = {}
    for regime, samples in queries.items():
        raw = {name: {arm: [] for arm in _ABLATIONS} for name in _PROTOCOLS}
        for query in samples:
            user = models.stages.context(_request(query, 1000))
            pools = {
                "catalogue": None,
                "sampled_unobserved": query.sampled_candidates(
                    catalogue, config.sampled_alternatives
                ),
            }
            if query.logged_negatives:
                pools["logged_mixed"] = query.logged_candidates
            for protocol, candidates in pools.items():
                outputs = _diagnostic_lists(
                    models, _request(query, 1000, candidates), user
                )
                for arm, ids in zip(_ABLATIONS, outputs, strict=True):
                    row = measures.measure(query, _history(user), ids, candidates)
                    raw[protocol][arm].append(row)
                    _archive(trace, row, regime, protocol, arm)
        diagnostics[regime] = {
            name: {
                "arms": {
                    arm: summarize(rows, len(catalogue), config.seeds)
                    for arm, rows in arms.items()
                },
                "pointwise_minus_retrieval": compare(
                    arms["pointwise"], arms["retrieval_only"], config.bootstrap_draws
                ),
                "mmr_minus_pointwise": compare(
                    arms["mmr"], arms["pointwise"], config.bootstrap_draws
                ),
            }
            for name, arms in raw.items()
        }

    return {
        "support": support,
        "conditions": conditions,
        "frontiers": _frontiers(conditions),
        "diagnostics": diagnostics,
    }


def _write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _plan(report: dict, digest: str) -> dict:
    return {
        "study_version": STUDY_VERSION,
        "validation_report_sha256": digest,
        "inputs_sha256": report["inputs_sha256"],
        "config": report["config"],
        "selection": [row["selected_fixed"] for row in report["results"]["conditions"]],
        "diagnostics": list(_PROTOCOLS),
    }


def _run(
    models: _ModelBundle,
    config: StudyConfig,
    stage: Path,
    partitions: dict[str, pd.DataFrame],
    lower: int,
    upper: int,
    *,
    plan: dict | None = None,
    test_hashes: dict | None = None,
) -> dict:
    traces = stage / "trace.jsonl"
    with traces.open("w", encoding="utf-8") as trace:
        results = _evaluate(
            models,
            partitions,
            lower,
            upper,
            config,
            trace,
            None if plan is None else plan["selection"],
        )
    report = {
        "study_version": STUDY_VERSION,
        "phase": "validation" if plan is None else "test",
        "policy_version": POLICY_VERSION,
        "config": asdict(config),
        "inputs_sha256": models.hashes,
        "window_bounds_ms": {"lower": lower, "upper_exclusive": upper},
        "runtime": models.runtime,
        "catalogue_items": len(models.stages.index),
        "trace_sha256": _sha256(traces),
        "results": results,
    }
    if plan is not None:
        report.update({"plan": plan, "test_partitions_sha256": test_hashes})
    save_frontier(results["frontiers"], report["phase"], stage / "frontier.svg")
    _write_json(stage / "report.json", report)
    return report


def validate_study(inputs: StudyInputs, study_dir: Path, config: StudyConfig) -> None:
    if study_dir.exists():
        raise FileExistsError(f"Study output already exists: {study_dir}")
    study_dir.parent.mkdir(parents=True, exist_ok=True)
    with (
        _open_models(inputs) as models,
        TemporaryDirectory(prefix=".study-", dir=study_dir.parent) as temp,
    ):
        stage = Path(temp) / "validation"
        stage.mkdir()
        report = _run(
            models,
            config,
            stage,
            models.replay.data.validation,
            models.validation_start,
            models.replay.cutoffs_ms["test"],
        )
        _write_json(stage / "plan.json", _plan(report, _sha256(stage / "report.json")))
        stage.rename(study_dir)


def test_study(inputs: StudyInputs, study_dir: Path) -> None:
    output = study_dir / "final"
    validation_path = study_dir / "report.json"
    if output.exists():
        raise FileExistsError(f"Frozen final study already exists: {output}")
    plan = json.loads((study_dir / "plan.json").read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (
        validation.get("phase") != "validation"
        or validation.get("study_version") != STUDY_VERSION
        or validation.get("policy_version") != POLICY_VERSION
        or plan != _plan(validation, _sha256(validation_path))
    ):
        raise ValueError("The frozen plan must match its validation report")
    config = StudyConfig(
        **{
            **plan["config"],
            "seeds": tuple(plan["config"]["seeds"]),
            "budgets_ms": tuple(plan["config"]["budgets_ms"]),
        }
    )
    lock = study_dir / ".final-running"
    lock.mkdir()
    try:
        if output.exists():
            raise FileExistsError(f"Frozen final study already exists: {output}")
        with (
            _open_models(inputs) as models,
            TemporaryDirectory(prefix=".test-", dir=study_dir) as temp,
        ):
            if models.hashes != plan["inputs_sha256"]:
                raise ValueError("Study input hashes differ from the frozen plan")
            stage = Path(temp) / "final"
            stage.mkdir()
            lower = models.replay.cutoffs_ms["test"]
            upper = np.iinfo(np.int64).max
            paths = {
                regime: inputs.bundle / regime / "test.csv.gz" for regime in REGIMES
            }
            partitions = {
                regime: _read_partition(path, origin, lower, upper)
                for origin, (regime, path) in enumerate(paths.items())
            }
            _run(
                models,
                config,
                stage,
                partitions,
                lower,
                int(upper),
                plan=plan,
                test_hashes={name: _sha256(path) for name, path in paths.items()},
            )
            stage.rename(output)
    finally:
        lock.rmdir()
