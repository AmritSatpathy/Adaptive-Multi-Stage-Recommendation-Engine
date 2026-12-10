"""Load the checksummed policy artifacts shared by offline evaluation and serving."""

import json
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import lightgbm
import numpy as np
import pandas as pd
import torch

from readams.evaluation.baselines import _sha256
from readams.evaluation.ranking import (
    RankingReplay,
    load_ranking_replay,
    ranking_threads,
    read_ranking_report,
)
from readams.retrieval.faiss_index import FaissIndex

from .cascade import BudgetCascade
from .controller import POLICY_VERSION, PROFILES, BudgetController, StageCosts
from .models import ModelStages


@dataclass(frozen=True)
class PolicyInputs:
    bundle: Path
    early_bundle: Path
    tower_run: Path
    flat_index: Path
    hnsw_index: Path
    ranking_run: Path
    policy_run: Path


@dataclass(frozen=True)
class PolicyModels:
    replay: RankingReplay
    stages: ModelStages
    cascade: BudgetCascade
    hashes: dict[str, object]
    validation_start: int
    runtime: dict[str, object]


@contextmanager
def open_policy_models(
    inputs: PolicyInputs, *, with_validation: bool = True
) -> Iterator[PolicyModels]:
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
            with_validation=with_validation,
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
            raise ValueError(
                "M8 calibration is incompatible with the frozen policy inputs"
            )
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
        yield PolicyModels(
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
