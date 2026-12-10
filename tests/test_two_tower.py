import asyncio
import json
import subprocess
import sys
from importlib.util import find_spec
from math import log1p
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from readams.data.config import timestamp_ms
from readams.data.schema import DAY_MS
from readams.evaluation.baselines import load_snapshot
from readams.retrieval.baselines import ExposureHistory, Request, TrainingData
from readams.retrieval.pair_sampling import PairSampler
from readams.retrieval.tower_data import USER_FEATURES, TowerData

torch = pytest.importorskip("torch", reason="Install the torch-cpu or torch-cuda extra")
from readams.evaluation.two_tower import (
    TowerRanker,
    load_tower_checkpoint,
    run_two_tower,
)
from readams.retrieval.two_tower import (
    TowerConfig,
    TwoTower,
    item_embeddings,
    masked_mean,
    retrieval_loss,
)

BASE = timestamp_ms("2022-04-22T00:00:00+08:00")


def _rows(*rows: tuple[int, int, int]) -> pd.DataFrame:
    frame = pd.DataFrame(
        rows, columns=["user_id", "video_id", "time_ms"], dtype=np.int64
    )
    frame["time_ms"] += BASE
    return frame


def _catalogue(path: Path) -> None:
    pd.DataFrame(
        {
            "video_id": [10, 11, 12, 13, 14],
            "upload_date": [
                "2022-04-21",
                "2022-04-22",
                "2022-04-23",
                None,
                "2022-04-18",
            ],
        }
    ).to_csv(path, index=False)


def test_histories_and_inbatch_mask_respect_feedback_lag_and_item_availability(
    tmp_path: Path,
):
    positives = _rows((1, 10, 10), (1, 11, 20), (1, 12, 30), (2, 10, 40), (2, 12, 50))
    exposed = pd.concat(
        [
            positives,
            _rows((1, 13, 5), (1, 13, 5), (3, 12, 25), (3, 14, 30)),
        ]
    )
    exposure = ExposureHistory(exposed, _rows(), label_lag_ms=5)
    catalogue = tmp_path / "catalogue.csv"
    _catalogue(catalogue)
    data = TowerData(TrainingData(positives, BASE + 100, exposure), catalogue)
    at = np.array([BASE + 30, BASE + 25, BASE + 30])
    users = data.encode_users(np.array([1, 1, 999]))
    features = data.user_inputs(users, at, 3)
    i10, i11, i12, i14 = data.encode_items(np.array([10, 11, 12, 14]))
    assert features.histories.tolist() == [[i11, i10, 0], [i10, 0, 0], [0, 0, 0]]
    assert features.numeric[:, 0].tolist() == pytest.approx([log1p(3), log1p(3), 0])
    assert features.numeric[:, 3].tolist() == pytest.approx([log1p(2), log1p(1), 0])
    # Same-day and future upload metadata are withheld even if the item later becomes warm.
    assert data.item_features[[i10, i11, i12], 1].tolist() == [1, 0, 0]
    batch_users = data.encode_users(np.array([1, 2, 3, 3, 1]))
    batch_items = np.array([i12, i10, i14, i12, i11])
    mask = data.in_batch_mask(
        batch_users, batch_items, BASE + np.array([30, 40, 50, 50, 80])
    )
    assert mask[0].tolist() == [True, False, False, False, False]
    assert mask[1, 0]
    assert mask[1, 2]
    assert mask.diagonal().all()


def test_popularity_proposal_uses_only_strictly_prior_distinct_exposures():
    positive = _rows((1, 10, 20))
    past = _rows((2, 11, 1), (3, 12, 1), (3, 12, 1), (3, 12, 2), (4, 12, 3), (3, 12, 4))
    future = _rows(*[(2, 11, time) for time in range(20, 70)], (2, 13, 20))

    def sampler(rows: pd.DataFrame, proposal: str) -> PairSampler:
        data = ExposureHistory(pd.concat([past, positive, rows]), _rows())
        return PairSampler(
            TrainingData(positive, BASE + 100, data), "unobserved", proposal
        )

    def draws(model: PairSampler) -> list[int]:
        generator = np.random.default_rng(42)
        return [int(model.items[model.draw_items(generator)[0]]) for _ in range(400)]

    baseline = draws(sampler(_rows(), "popularity"))
    assert baseline == draws(sampler(future, "popularity"))
    assert set(baseline) == {11, 12}
    assert 0.73 < baseline.count(12) / len(baseline) < 0.86
    uniform = draws(sampler(future, "uniform"))
    assert 0.43 < uniform.count(12) / len(uniform) < 0.57


@pytest.mark.parametrize("similarity", ["dot", "cosine"])
def test_tower_shapes_and_batched_scores(similarity: str):
    config = TowerConfig(embedding_dim=5, hidden_dim=8, similarity=similarity)
    model = TwoTower(config, 3, torch.zeros(4, 2)).eval()
    users = torch.tensor([1, 2])
    history = torch.tensor([[1, 0, 2], [0, 0, 0]])
    numeric = torch.ones(2, USER_FEATURES)
    items = torch.tensor([1, 2, 3])
    query = model.encode_users(users, history, numeric)
    vectors = model.encode_items(items)
    assert query.shape == (2, 5)
    assert vectors.shape == (3, 5)
    shared = model(users, history, numeric, items)
    local = model(users, history, numeric, torch.tensor([[1, 3], [2, 1]]))
    torch.testing.assert_close(shared, query @ vectors.T)
    torch.testing.assert_close(
        local, torch.stack((shared[0, [0, 2]], shared[1, [1, 0]]))
    )
    if similarity == "cosine":
        torch.testing.assert_close(vectors.norm(dim=1), torch.ones(3))
        torch.testing.assert_close(query.norm(dim=1), torch.ones(2))
    torch.testing.assert_close(
        item_embeddings(model, items, 1), item_embeddings(model, items, 2)
    )
    assert item_embeddings(model, items[:0], 1).shape == (0, 5)


def test_pooling_masks_padding_and_none_ignores_history_embeddings():
    embeddings = torch.tensor(
        [[[1.0, 2.0], [3.0, 6.0], [100.0, 200.0]], [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]]
    )
    valid = torch.tensor([[True, True, False], [False, False, False]])
    torch.testing.assert_close(
        masked_mean(embeddings, valid), torch.tensor([[2.0, 4.0], [0.0, 0.0]])
    )
    model = TwoTower(TowerConfig(pooling="none"), 2, torch.zeros(3, 2))
    ids, numeric = torch.tensor([1]), torch.ones(1, USER_FEATURES)
    torch.testing.assert_close(
        model.encode_users(ids, torch.tensor([[1]]), numeric),
        model.encode_users(ids, torch.tensor([[2]]), numeric),
    )


@pytest.mark.parametrize("loss", ["softmax", "bpr"])
def test_masked_losses_match_manual_expectations_and_mask_gradients(loss: str):
    logits = torch.tensor([[1.0, 0.0, 90.0], [200.0, 0.5, 99.0]], requires_grad=True)
    valid = torch.tensor([[True, True, False], [False, True, False]])
    value = retrieval_loss(logits, valid, torch.tensor([0, 1]), loss)
    assert value.item() == pytest.approx(log1p(float(np.exp(-1))))
    value.backward()
    assert logits.grad[0, 2] == 0
    assert not logits.grad[1].any()
    assert logits.grad[0, 0] < 0


@pytest.fixture
def prepared(tmp_path: Path) -> Path:
    root = tmp_path / "prepared"
    (root / "standard").mkdir(parents=True)
    (root / "random").mkdir()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "config": {"target": "is_click"},
                "cutoffs_ms": {"validation": BASE + 100, "test": BASE + 200},
            }
        )
    )
    _catalogue(root / "catalogue_upload_dates.csv.gz")
    train = _rows(
        (1, 10, 1),
        (2, 11, 2),
        (3, 12, 3),
        (4, 13, 4),
        (1, 10, 10),
        (2, 11, 20),
        (3, 12, 30),
        (4, 13, 40),
    )
    train.assign(tab=1, label=[0, 0, 0, 0, 1, 1, 1, 1], is_rand=0).to_csv(
        root / "standard/train.csv.gz", index=False
    )
    for source, is_rand in (("standard", 0), ("random", 1)):
        _rows((999, 10, 110)).assign(tab=1, label=1, is_rand=is_rand).to_csv(
            root / source / "validation.csv.gz", index=False
        )
        (root / source / "test.csv.gz").write_text("Reserved test partition")
    return root


def test_cli_reloads_best_checkpoint_stops_early_and_reproduces_exports(
    prepared: Path, tmp_path: Path
):
    command = [
        sys.executable,
        "-c",
        "from readams import main; main()",
        "two-tower",
        "--bundle",
        str(prepared),
        "--batch-size",
        "4",
        "--embedding-dim",
        "4",
        "--epochs",
        "4",
        "--patience",
        "1",
        "--k",
        "2",
        "--label-lag-minutes",
        "0",
        "--seed",
        "123",
        "--similarity",
        "dot",
        "--loss",
        "bpr",
        "--output-dir",
    ]
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        subprocess.run(
            [*command, str(output)], check=True, capture_output=True, text=True
        )
    report = json.loads((first / "report.json").read_text())
    assert report["best_epoch"] == 1
    assert len(report["epochs"]) == 2
    assert report["epochs"][0]["supported_anchors"] == 4
    assert (
        report["validation"]["standard"]["overall"]["metrics"]["two_tower"]["ndcg_at_k"]
        == 1
    )
    assert len(report["inputs_sha256"]) == 5
    assert (first / "report.json").read_bytes() == (second / "report.json").read_bytes()
    loaded = load_tower_checkpoint(first / "best.pt")
    assert loaded.epoch == 1
    snapshot = load_snapshot(prepared, 0, with_history=True)
    data = TowerData(snapshot.training, prepared / "catalogue_upload_dates.csv.gz")
    ranker = TowerRanker(
        loaded.model,
        data,
        snapshot.training,
        loaded.trained_users,
        loaded.trained_items,
    )
    assert ranker.recommend(
        Request(999, BASE + 100), np.array([10, 11, 12, 13]), 2
    ).tolist() == [10, 11]
    with (
        np.load(first / "items.npz", allow_pickle=False) as vectors,
        np.load(second / "items.npz", allow_pickle=False) as repeated,
    ):
        assert vectors["item_ids"].tolist() == [10, 11, 12, 13]
        assert vectors["embeddings"].shape == (4, 4)
        assert vectors["similarity"].item() == "dot"
        np.testing.assert_array_equal(vectors["embeddings"], repeated["embeddings"])
        expected = item_embeddings(loaded.model, torch.tensor([1, 2, 3, 4]), 2)
        np.testing.assert_allclose(
            vectors["embeddings"], expected.numpy(), rtol=1e-5, atol=1e-7
        )


def test_ann_benchmark_cli_replays_warm_validation_and_rejects_mismatched_vectors(
    prepared: Path, tmp_path: Path
):
    pytest.importorskip("faiss", reason="Install the faiss extra")
    rows = _rows((1, 10, 110), (2, 11, 111), (999, 10, 112))
    rows.assign(tab=1, label=[1, 0, 1], is_rand=0).to_csv(
        prepared / "standard/validation.csv.gz", index=False
    )
    tower = tmp_path / "tower"
    run_two_tower(
        prepared,
        tower,
        TowerConfig(embedding_dim=5, batch_size=4, epochs=1),
        label_lag_minutes=0,
        k=2,
    )
    command = [
        sys.executable,
        "-c",
        "from readams import main; main()",
        "ann-benchmark",
        "--bundle",
        str(prepared),
        "--tower-run",
        str(tower),
        "--queries",
        "5",
        "--candidate-counts",
        "2",
        "--search-efforts",
        "8",
        "--batch-sizes",
        "2",
        "--repeats",
        "1",
        "--output",
    ]
    output = tmp_path / "report.json"
    subprocess.run([*command, str(output)], check=True, capture_output=True, text=True)
    report = json.loads(output.read_text())
    assert report["queries"] == 2
    assert report["query_source"]["standard_user_days"] == 3
    assert report["query_source"]["warm_user_days"] == 2
    assert report["query_source"]["validation_start_ms"] == BASE + 100
    assert report["item_count"] == 4
    assert {row["algorithm"] for row in report["results"]} == {"flat", "hnsw"}

    path = tower / "items.npz"
    with np.load(path, allow_pickle=False) as vectors:
        data = dict(vectors)
    data["embeddings"][0, 0] += 0.25
    np.savez(path, **data)
    rejected = tmp_path / "mismatched.json"
    failed = subprocess.run(
        [*command, str(rejected)], check=False, capture_output=True, text=True
    )
    assert failed.returncode == 2
    assert "item vectors do not match the checkpoint" in failed.stderr
    assert not rejected.exists()


def test_chronological_ranking_reranking_and_budget_cascade_cli(
    prepared: Path, tmp_path: Path
):
    lightgbm = pytest.importorskip("lightgbm", reason="Install the ranking extra")
    pytest.importorskip("faiss", reason="Install the faiss extra")
    from readams.evaluation.ranking import (
        RankingConfig,
        load_ranking_replay,
        run_ranking,
    )
    from readams.policy.cascade import BudgetCascade, CascadeRequest
    from readams.policy.controller import BudgetController, StageCosts
    from readams.policy.models import ModelStages
    from readams.ranking.lightgbm_rankers import RankerConfig
    from readams.retrieval.faiss_index import FaissIndex

    early_manifest = prepared / "manifest.json"
    manifest = json.loads(early_manifest.read_text())
    manifest["config"].update({"seed": 42, "user_sample_fraction": 1.0})
    manifest["sources"] = {"fixture.csv": {"sha256": "same-source"}}
    early_manifest.write_text(json.dumps(manifest))

    late = tmp_path / "late"
    (late / "standard").mkdir(parents=True)
    (late / "random").mkdir()
    (late / "manifest.json").write_text(
        json.dumps(
            {
                **manifest,
                "cutoffs_ms": {"validation": BASE + DAY_MS, "test": BASE + 3 * DAY_MS},
            }
        )
    )
    _catalogue(late / "catalogue_upload_dates.csv.gz")
    prefix = pd.concat(
        [
            pd.read_csv(prepared / "standard/train.csv.gz"),
            pd.read_csv(prepared / "standard/validation.csv.gz"),
        ]
    )
    ranking_train = _rows((1, 10, 205), (1, 11, 210), (2, 12, 220), (2, 13, 250))
    pd.concat(
        [prefix, ranking_train.assign(tab=1, label=[1, 0, 0, 1], is_rand=0)]
    ).to_csv(late / "standard/train.csv.gz", index=False)
    for regime, is_rand, user in (("standard", 0, 1), ("random", 1, 2)):
        _rows(
            (user, 10, DAY_MS + 310),
            (user, 11, DAY_MS + 325),
            (user, 10, 2 * DAY_MS + 310),
            (user, 11, 2 * DAY_MS + 325),
            (3, 10, 2 * DAY_MS + 340),
            (3, 11, 2 * DAY_MS + 350),
        ).assign(tab=1, label=[1, 0, 1, 0, 1, 0], is_rand=is_rand).to_csv(
            late / regime / "validation.csv.gz", index=False
        )
        (late / regime / "test.csv.gz").write_text("Reserved test partition")

    tower = tmp_path / "early-tower"
    run_two_tower(
        prepared,
        tower,
        TowerConfig(embedding_dim=5, batch_size=4, epochs=1),
        label_lag_minutes=0,
        k=2,
    )
    base = [sys.executable, "-c", "from readams import main; main()"]
    index = tmp_path / "early-flat"
    subprocess.run(
        [
            *base,
            "index-build",
            "--items",
            str(tower / "items.npz"),
            "--output-dir",
            str(index),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    output = tmp_path / "ranking"
    subprocess.run(
        [
            *base,
            "ranking",
            "--bundle",
            str(late),
            "--early-bundle",
            str(prepared),
            "--tower-run",
            str(tower),
            "--index",
            str(index),
            "--output-dir",
            str(output),
            "--rounds",
            "3",
            "--candidate-count",
            "4",
            "--k",
            "1",
            "2",
            "--label-lag-minutes",
            "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((output / "report.json").read_text())
    assert report["cutoffs_ms"]["ranker_fit_start"] == BASE + 200
    assert report["cutoffs_ms"]["ranker_fit_labels_end"] == BASE + DAY_MS
    assert report["training"]["retrieved_labeled_rows"] == 4
    assert report["training"]["mixed_windows"] == 2
    for regime in ("standard", "random"):
        measured = report["validation"][regime]
        assert measured["support"]["retrieved_labeled_rows"] == 6
        assert measured["support"]["mixed_windows"] == 3
        assert set(measured["ranking_metrics_mixed_windows"]) == {
            "retrieval",
            "pointwise",
            "lambdamart",
        }
        assert measured["pointwise_on_all_retrieved_labeled_rows"]["rows"] == 6
    assert (output / "pointwise.txt").is_file()
    assert (output / "lambdamart.txt").is_file()
    reranking = tmp_path / "reranking.json"
    reranking_command = [
        *base,
        "reranking",
        "--bundle",
        str(late),
        "--early-bundle",
        str(prepared),
        "--tower-run",
        str(tower),
        "--index",
        str(index),
        "--ranking-run",
        str(output),
        "--output",
        str(reranking),
        "--ranker",
        "lambdamart",
        "--limit",
        "2",
        "--relevance-weights",
        "0",
        "0.75",
    ]
    subprocess.run(reranking_command, check=True, capture_output=True, text=True)
    sweep = json.loads(reranking.read_text())
    assert sweep["catalogue_items"] == 4
    assert sweep["reranking_config"]["ranker"] == "lambdamart"
    assert "ranker_model" in sweep["inputs_sha256"]
    for regime in ("standard", "random"):
        comparison = sweep["validation"][regime]
        assert comparison["support"] == report["validation"][regime]["support"]
        assert set(comparison["arms"]) == {
            "ranked",
            "mmr_0.0",
            "mmr_0.75",
            "novelty_only",
            "mmr_0.0_novelty",
            "mmr_0.75_novelty",
        }
        baseline = comparison["arms"]["ranked"]
        expected = report["validation"][regime]["ranking_metrics_mixed_windows"][
            "lambdamart"
        ]
        assert baseline["at_1"]["ndcg"] == expected["ndcg_at_1"]
        assert baseline["at_2"]["recall"] == expected["recall_at_2"]
        assert baseline["at_1"]["intra_list_diversity"] is None
        assert baseline["at_2"]["intra_list_diversity"] is not None
        assert baseline["at_2"]["catalogue_coverage"] == 0.5
        assert all(
            arm["at_2"]["mean_returned"] == 2 for arm in comparison["arms"].values()
        )

    hnsw = tmp_path / "early-hnsw"
    subprocess.run(
        [
            *base,
            "index-build",
            "--algorithm",
            "hnsw",
            "--items",
            str(tower / "items.npz"),
            "--output-dir",
            str(hnsw),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    policy = tmp_path / "policy"
    subprocess.run(
        [
            *base,
            "policy-benchmark",
            "--bundle",
            str(late),
            "--early-bundle",
            str(prepared),
            "--tower-run",
            str(tower),
            "--index",
            str(index),
            "--hnsw-index",
            str(hnsw),
            "--ranking-run",
            str(output),
            "--output-dir",
            str(policy),
            "--calibration-days",
            "1",
            "--samples-per-regime",
            "2",
            "--budgets-ms",
            "0.01",
            "1000",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    measured = json.loads((policy / "report.json").read_text())
    assert measured["cutoffs_ms"]["calibration_end"] == BASE + 2 * DAY_MS
    assert set(measured["calibration"]["costs_ms"]) == {"fast", "balanced", "quality"}
    assert all(
        cost["ranking"] > 0 for cost in measured["calibration"]["costs_ms"].values()
    )
    assert len(measured["measurement"]["conditions"]) == 4
    for condition in measured["measurement"]["conditions"]:
        for regime in ("standard", "random"):
            outcomes = condition["regimes"][regime]
            assert set(outcomes) == {"fast", "balanced", "quality", "adaptive"}
            assert all(outcome["requests"] == 2 for outcome in outcomes.values())
            assert outcomes["quality"]["mean_returned"] == 4
            assert outcomes["quality"]["stages"]["controller"]["calls"] == 2
            if condition["budget_ms"] == 0.01:
                assert outcomes["adaptive"]["exits"] == {"budget_fallback": 2}
                assert outcomes["quality"]["actual_miss_rate"] == 1
    trace = [
        json.loads(line) for line in (policy / "trace.jsonl").read_text().splitlines()
    ]
    assert len(trace) == 70
    assert all(
        row["request"]["time_ms"]
        == (BASE + DAY_MS if row["phase"] == "calibration" else BASE + 2 * DAY_MS)
        for row in trace
    )
    assert all(row["eligible_positives"] == 1 for row in trace)
    assert all(len(set(row["returned"])) == len(row["returned"]) <= 4 for row in trace)

    replay = load_ranking_replay(
        late,
        prepared,
        tower,
        index,
        RankingConfig(candidate_count=4, ks=(1, 2), label_lag_minutes=0),
    )
    stages = ModelStages(
        replay,
        FaissIndex.load(hnsw),
        lightgbm.Booster(model_file=str(output / "pointwise.txt")),
        1,
    )
    engine = BudgetCascade(
        stages,
        BudgetController(
            {name: StageCosts(1, 1, 1) for name in ("fast", "balanced", "quality")}, 0
        ),
    )
    for user in (1, 999):
        filtered = engine.recommend(
            CascadeRequest(
                user, BASE + DAY_MS, 1, 1000, allowed_item_ids=np.array([10, 999, 13])
            ),
            "quality",
        )
        assert set(filtered.item_ids) == {10, 13}
        assert filtered.trace.exit == ("reranking" if user == 1 else "cold_start")

    study = tmp_path / "study"
    study_cli = [
        *base,
        "offline-study",
        "--bundle",
        str(late),
        "--early-bundle",
        str(prepared),
        "--tower-run",
        str(tower),
        "--index",
        str(index),
        "--hnsw-index",
        str(hnsw),
        "--ranking-run",
        str(output),
        "--policy-run",
        str(policy),
        "--study-dir",
        str(study),
    ]
    # Validation succeeds while the test files still contain only a sentinel.
    subprocess.run(
        [
            *study_cli,
            "--phase",
            "validation",
            "--seeds",
            "42",
            "123",
            "--budgets-ms",
            "0.01",
            "1000",
            "--samples-per-regime",
            "2",
            "--sampled-alternatives",
            "2",
            "--bootstrap-draws",
            "20",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (study / "frontier.svg").is_file()
    plan_path = study / "plan.json"
    original_plan = plan_path.read_bytes()
    plan = json.loads(original_plan)
    assert plan["selection"][0] is None
    assert plan["selection"][1] in {"fast", "balanced", "quality"}
    validation = json.loads((study / "report.json").read_text())
    assert validation["results"]["support"]["standard"]["sampled_windows"] == 2
    logged = validation["results"]["diagnostics"]["standard"]["logged_mixed"]
    sampled = validation["results"]["diagnostics"]["standard"]["sampled_unobserved"]
    assert logged["arms"]["mmr"]["all"]["mean_candidates_available"] == 2
    assert sampled["arms"]["mmr"]["all"]["mean_candidates_available"] == 3
    assert logged["pointwise_minus_retrieval"]["all"]["ndcg"]["interval_95"] is not None
    plan_path.write_text(json.dumps({**plan, "selection": ["quality", "fast"]}))
    rejected = subprocess.run(
        [*study_cli, "--phase", "test"], check=False, capture_output=True, text=True
    )
    assert rejected.returncode == 2
    assert "frozen plan must match" in rejected.stderr
    assert not (study / "final").exists()
    plan_path.write_bytes(original_plan)

    for regime, is_rand in (("standard", 0), ("random", 1)):
        _rows(
            (1, 10, 3 * DAY_MS + 110),
            (1, 11, 3 * DAY_MS + 120),
            (3, 10, 3 * DAY_MS + 130),
            (3, 11, 3 * DAY_MS + 140),
        ).assign(tab=1, label=[1, 0, 1, 0], is_rand=is_rand).to_csv(
            late / regime / "test.csv.gz", index=False
        )
    subprocess.run(
        [*study_cli, "--phase", "test"], check=True, capture_output=True, text=True
    )
    final = json.loads((study / "final/report.json").read_text())
    assert (study / "final/frontier.svg").is_file()
    assert final["phase"] == "test" and final["plan"] == plan
    assert set(final["test_partitions_sha256"]) == {"standard", "random"}
    assert final["window_bounds_ms"]["lower"] == BASE + 3 * DAY_MS
    for condition, fixed in zip(
        final["results"]["conditions"], plan["selection"], strict=True
    ):
        assert set(condition["regimes"]["standard"]["arms"]) == (
            {"adaptive", fixed} if fixed else {"adaptive"}
        )
    duplicate = subprocess.run(
        [*study_cli, "--phase", "test"], check=False, capture_output=True, text=True
    )
    assert duplicate.returncode == 2
    assert "Frozen final study already exists" in duplicate.stderr

    if find_spec("fastapi") is not None:
        from httpx import ASGITransport, AsyncClient

        from readams.policy.artifacts import PolicyInputs, open_policy_models
        from readams.serving.api import create_app
        from readams.serving.schema import fingerprint

        inputs = PolicyInputs(late, prepared, tower, index, hnsw, output, policy)
        with open_policy_models(inputs, with_validation=False) as verified:
            assert verified.replay.data.validation == {}
            assert verified.replay.generator.replay.snapshot.validation == {}
            expected = fingerprint(verified.hashes)

        async def check_api():
            app = create_app(inputs)
            async with (
                app.router.lifespan_context(app),
                AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://test"
                ) as client,
            ):

                async def recommend(**kwargs):
                    # Poll the worker's completion in this socket-free ASGI test.
                    task = asyncio.create_task(client.post("/recommend", **kwargs))
                    async with asyncio.timeout(10):
                        while not task.done():
                            await asyncio.sleep(0.01)
                    return task.result()

                health = await client.get("/health")
                assert health.status_code == 200
                assert health.json()["bundle_sha256"] == expected
                assert health.json()["catalogue_items"] == 4
                assert health.json()["min_time_ms"] == BASE + DAY_MS
                template = {
                    "user_id": 1,
                    "time_ms": BASE + DAY_MS,
                    "tab": 1,
                    "budget_ms": 5000,
                }
                for mode in ("fast", "balanced", "quality", "adaptive"):
                    response = await recommend(json={**template, "mode": mode})
                    assert response.status_code == 200
                    served = response.json()
                    assert set(served["item_ids"]) == {10, 11, 12, 13}
                    assert served["trace"]["mode"] == mode
                    assert served["trace"]["retrieval_profile"] == (
                        mode if mode != "adaptive" else "balanced"
                    )
                    assert set(served["trace"]["stages_ms"]) == {
                        "context",
                        "controller",
                        "retrieval",
                        "ranking",
                        "reranking",
                    }
                    assert served["trace"]["total_ms"] >= served["queue_ms"] >= 0
                    assert (
                        float(response.headers["x-readams-server-ms"])
                        >= served["trace"]["total_ms"]
                    )
                for user in (1, 999):
                    filtered = (
                        await recommend(
                            json={
                                **template,
                                "user_id": user,
                                "mode": "fast",
                                "allowed_item_ids": [999, 13, 10],
                            },
                        )
                    ).json()
                    assert set(filtered["item_ids"]) == {10, 13}
                    assert filtered["trace"]["exit"] == (
                        "reranking" if user == 1 else "cold_start"
                    )
                tiny = (
                    await recommend(json={**template, "budget_ms": 0.000001})
                ).json()
                assert (
                    tiny["trace"]["exit"] == "budget_fallback"
                    and tiny["trace"]["actual_miss"]
                )
                empty = (
                    await recommend(json={**template, "allowed_item_ids": []})
                ).json()
                assert empty["item_ids"] == []
                for invalid in (
                    {"mode": "turbo"},
                    {"user_id": "1"},
                    {"user_id": 2**63},
                    {"budget_ms": 0},
                    {"allowed_item_ids": [False]},
                    {"time_ms": BASE},
                    {"queued_ms": 4},
                    {"in_flight": 0},
                ):
                    rejected_request = await recommend(json={**template, **invalid})
                    assert rejected_request.status_code == 422
                invalid_nan = await client.post(
                    "/recommend",
                    content='{"user_id":1,"budget_ms":NaN}',
                    headers={"content-type": "application/json"},
                )
                assert invalid_nan.status_code == 422

        asyncio.run(check_api())
        policy_report = policy / "report.json"
        original = policy_report.read_bytes()
        altered = json.loads(original)
        altered["inputs_sha256"]["pointwise_model"] = "mismatch"
        policy_report.write_text(json.dumps(altered))

        async def check_startup_rejects_mixed_artifacts():
            app = create_app(inputs)
            async with app.router.lifespan_context(app):
                pytest.fail("the server loaded a mixed artifact bundle")

        with pytest.raises(
            ValueError, match="incompatible with the frozen policy inputs"
        ):
            asyncio.run(check_startup_rejects_mixed_artifacts())
        policy_report.write_bytes(original)

    # The replay rejects an M6 report whose support no longer describes the data.
    report["validation"]["random"]["support"]["mixed_windows"] += 1
    (output / "report.json").write_text(json.dumps(report))
    refused = tmp_path / "refused.json"
    reranking_command[reranking_command.index(str(reranking))] = str(refused)
    result = subprocess.run(
        reranking_command, check=False, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "Replayed support differs from M6 for random" in result.stderr
    assert not refused.exists()

    with pytest.raises(ValueError, match="separate ranker training window"):
        run_ranking(
            prepared,
            prepared,
            tower,
            index,
            tmp_path / "leak",
            RankingConfig(candidate_count=4, ks=(1,), label_lag_minutes=0),
            RankerConfig(rounds=1),
        )
