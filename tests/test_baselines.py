import json
import subprocess
import sys
from math import log2
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from readams.data.config import timestamp_ms
from readams.data.schema import DAY_MS
from readams.evaluation.baselines import BaselineConfig, evaluate_baselines
from readams.evaluation.metrics import binary_rank_metrics
from readams.retrieval.baselines import (
    ItemItemCF,
    Popularity,
    RandomRecommender,
    Request,
    TrainingData,
)

CUTOFF = timestamp_ms("2022-04-22T12:00:00+08:00")
NEXT_DAY = CUTOFF + DAY_MS // 2
TEST = NEXT_DAY + DAY_MS


def _training(*events: tuple[int, int, int]) -> TrainingData:
    positives = pd.DataFrame(
        events, columns=["user_id", "video_id", "time_ms"], dtype=np.int64
    )
    return TrainingData(positives, CUTOFF)


def test_popularity_recency_and_ties():
    training = _training(
        (1, 20, CUTOFF - 3 * DAY_MS),
        (2, 20, CUTOFF - 6 * DAY_MS),
        (2, 10, CUTOFF - DAY_MS),
        (3, 11, CUTOFF - DAY_MS),
    )
    items = np.array([10, 11, 20, 99], dtype=np.int64)
    request = Request(999, CUTOFF)
    popularity = Popularity().fit(training)
    decay = Popularity(half_life_days=3).fit(training)
    assert popularity.recommend(request, items, 3).tolist() == [20, 10, 11]
    assert popularity.recommend(request, items, 2).tolist() == [20, 10]
    assert decay.score(items).tolist() == pytest.approx(
        [2 ** (-1 / 3), 2 ** (-1 / 3), 0.75, 0]
    )
    assert decay.recommend(request, items, 10).tolist() == [10, 11, 20, 99]
    assert decay.recommend(Request(999, NEXT_DAY), items, 10).tolist() == [
        10,
        11,
        20,
        99,
    ]


def test_random_is_seeded_per_request_and_respects_candidates():
    items = np.arange(10, 30, dtype=np.int64)
    request = Request(0, CUTOFF)
    model = RandomRecommender(2).fit(_training())
    initial = model.recommend(request, items, 10)
    model.recommend(Request(1, CUTOFF), items, 10)
    assert np.array_equal(initial, model.recommend(request, items, 10))
    assert not np.array_equal(
        initial, RandomRecommender(3).recommend(request, items, 10)
    )
    assert len(set(initial)) == 10
    assert set(initial).issubset(set(items))
    assert set(model.recommend(request, items, 30)) == set(items)
    assert model.recommend(request, items[:0], 10).size == 0


def test_cf_cosine_uses_distinct_users_and_excludes_self_similarity():
    when = CUTOFF - 100
    training = _training(
        (0, 1, when),
        (0, 1, when - 1),
        (1, 1, when),
        (1, 2, when),
        (1, 3, when),
        (2, 1, when),
        (2, 2, when),
        *((user, 2, when) for user in range(3, 7)),
    )
    items = np.array([1, 2, 3, 40], dtype=np.int64)
    request = Request(0, CUTOFF)
    model = ItemItemCF(neighbors=2).fit(training)
    # Cosine(1, 3) = 1/sqrt(3) > Cosine(1, 2) = 2/sqrt(18), despite fewer co-clicks.
    assert model.recommend(request, items, 4).tolist() == [3, 2, 1, 40]
    assert model.recommend(Request(99, CUTOFF), items, 4).tolist() == [2, 1, 3, 40]
    limited = ItemItemCF(neighbors=1).fit(training)
    assert limited.recommend(request, np.array([1, 40]), 2).tolist() == [1, 40]


def test_cf_retains_lower_item_id_at_neighbor_boundary_and_combines_history():
    when = CUTOFF - 100
    training = _training(
        (0, 1, when),
        (0, 4, when),
        (1, 1, when),
        (1, 2, when),
        (1, 3, when),
        (2, 4, when),
        (2, 3, when),
    )
    model = ItemItemCF(neighbors=1).fit(training)
    # Item 1 keeps 2. Item 4 has equal cosine with 1 and 3, and keeps 1.
    result = model.recommend(Request(0, CUTOFF), np.array([1, 2, 3, 4]), 4)
    assert result.tolist() == [2, 1, 3, 4]


def test_empty_positive_history_falls_back_deterministically():
    model = ItemItemCF().fit(_training())
    request = Request(99, CUTOFF)
    items = np.array([5, 40, 90], dtype=np.int64)
    assert model.recommend(request, items, 2).tolist() == [5, 40]
    assert model.recommend(request, items[:0], 2).size == 0


def test_metrics_with_short_lists_and_cutoffs():
    ranked = np.array([5, 4, 7], dtype=np.int64)
    recall, ndcg = binary_rank_metrics(ranked, {4, 7, 20}, 2)
    assert recall == pytest.approx(1 / 3)
    assert ndcg == pytest.approx((1 / log2(3)) / (1 + 1 / log2(3)))
    assert binary_rank_metrics(ranked[:0], {4}, 10) == (0, 0)
    assert binary_rank_metrics(ranked[:1], {5}, 10) == (1, 1)
    with pytest.raises(ValueError, match="at least one"):
        binary_rank_metrics(ranked, set(), 2)


@pytest.mark.parametrize("config", [{"k": 0}, {"seeds": (3, 3)}, {"seeds": (-1,)}])
def test_invalid_evaluation_config(config: dict[str, object]):
    with pytest.raises(ValueError):
        BaselineConfig(**config)


def test_training_rejects_cutoff_ties():
    with pytest.raises(ValueError, match="strictly precede"):
        _training((1, 2, CUTOFF))


def _write_rows(
    path: Path, events: list[tuple[int, int, int, int]], regime: int
) -> None:
    frame = pd.DataFrame(events, columns=["user_id", "video_id", "time_ms", "label"])
    frame.assign(tab=1, is_rand=regime).to_csv(path, index=False)


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    path = tmp_path / "bundle"
    (path / "standard").mkdir(parents=True)
    (path / "random").mkdir()
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "cutoffs_ms": {"validation": CUTOFF, "test": TEST},
                "config": {"target": "is_like"},
            }
        )
    )
    earlier = CUTOFF - 60 * 60_000 - 10
    _write_rows(
        path / "standard/train.csv.gz",
        [
            (1, 10, earlier, 1),
            (1, 10, earlier, 1),
            (1, 11, earlier, 1),
            (2, 11, earlier, 0),
            (3, 12, earlier, 0),
            (1, 15, earlier, 1),
            (1, 15, earlier, 0),
            (4, 16, CUTOFF - 60 * 60_000, 1),
        ],
        0,
    )
    _write_rows(
        path / "standard/validation.csv.gz",
        [
            (1, 10, CUTOFF, 1),
            (1, 20, CUTOFF, 1),
            (2, 11, CUTOFF, 0),
            (9, 10, CUTOFF, 1),
            (2, 12, CUTOFF + 1, 0),
            (2, 12, CUTOFF + 1, 1),
            (1, 20, NEXT_DAY, 1),
            (1, 21, NEXT_DAY, 1),
            (2, 12, NEXT_DAY, 1),
        ],
        0,
    )
    _write_rows(
        path / "random/validation.csv.gz",
        [
            (1, 99, CUTOFF + 100, 1),
            (9, 10, CUTOFF + 100, 1),
            (9, 20, NEXT_DAY, 1),
            (9, 99, NEXT_DAY, 1),
            (7, 21, NEXT_DAY, 1),
        ],
        1,
    )
    for relative in (
        "standard/test.csv.gz",
        "random/test.csv.gz",
        "random/train.csv.gz",
    ):
        (path / relative).write_text("This partition must never be read")
    return path


def test_matched_validation_respects_cutoffs_exposure_support_and_cohorts(bundle: Path):
    report = evaluate_baselines(bundle, BaselineConfig(k=1, seeds=(42,)))
    assert report["target"] == "is_like"
    assert report["training"]["positive_rows"] == 2
    assert report["training"]["collapsed_repeated_label_rows"] == 1
    assert report["training"]["conflicting_keys"] == 1
    standard = report["validation"]["standard"]
    random = report["validation"]["random"]
    assert standard["label_audit"]["conflicting_keys"] == 1
    assert [day["anchor_ms"] for day in standard["days"]] == [CUTOFF, NEXT_DAY]
    assert [day["eligible_candidates"] for day in standard["days"]] == [5, 6]
    assert [day["eligible_candidates"] for day in random["days"]] == [5, 6]
    summary = standard["overall"]
    assert summary["queries"] == 5
    assert summary["scored_queries"] == 4
    assert summary["candidate_pairs"] == 27
    assert summary["scored_candidate_pairs"] == 22
    assert summary["observed_positive_items"] == 6
    assert summary["eligible_positive_items"] == 4
    assert summary["eligible_cold_item_positives"] == 1
    assert summary["ineligible_positive_items"] == 2
    assert summary["metrics"]["popularity"] == {"recall_at_k": 0.5, "ndcg_at_k": 0.5}
    assert standard["cohorts"]["cold_user"]["scored_queries"] == 1
    assert standard["cohorts"]["train_seen_without_positive"]["scored_queries"] == 1
    assert random["overall"]["observed_positive_items"] == 5
    assert random["overall"]["eligible_positive_items"] == 2
    assert random["overall"]["scored_queries"] == 2
    assert (
        random["cohorts"]["train_positive"]["metrics"]["popularity"]["recall_at_k"]
        is None
    )


def test_random_validation_is_optional_and_cannot_update_training(bundle: Path):
    config = BaselineConfig(k=1, seeds=(1,))
    original = evaluate_baselines(bundle, config)
    _write_rows(bundle / "random/validation.csv.gz", [], 1)
    updated = evaluate_baselines(bundle, config)
    assert updated["training"] == original["training"]
    assert updated["validation"]["standard"] == original["validation"]["standard"]
    assert updated["validation"]["random"]["overall"]["queries"] == 0


def test_training_label_gap_changes_labels_and_preserves_candidate_admission(
    bundle: Path,
):
    with_gap = evaluate_baselines(bundle, BaselineConfig(k=1, seeds=(1,)))
    without_gap = evaluate_baselines(
        bundle, BaselineConfig(k=1, seeds=(1,), label_lag_minutes=0)
    )
    assert with_gap["training"]["rows_in_label_gap"] == 1
    assert with_gap["training"]["positive_rows"] == 2
    assert without_gap["training"]["rows_in_label_gap"] == 0
    assert without_gap["training"]["positive_rows"] == 3
    assert (
        with_gap["validation"]["standard"]["days"]
        == without_gap["validation"]["standard"]["days"]
    )


def test_standard_validation_outcomes_cannot_change_random_recommendations(
    bundle: Path,
):
    config = BaselineConfig(k=1, seeds=(1,))
    original = evaluate_baselines(bundle, config)
    path = bundle / "standard/validation.csv.gz"
    validation = pd.read_csv(path)
    validation.assign(label=1 - validation["label"]).to_csv(path, index=False)
    updated = evaluate_baselines(bundle, config)
    assert updated["training"] == original["training"]
    assert updated["validation"]["random"] == original["validation"]["random"]


def test_validation_rejects_rows_at_test_boundary(bundle: Path):
    _write_rows(bundle / "standard/validation.csv.gz", [(1, 1, TEST, 1)], 0)
    with pytest.raises(ValueError, match="outside the declared time interval"):
        evaluate_baselines(bundle, BaselineConfig())


def test_cli_writes_a_reproducible_report_without_replacing_it(
    bundle: Path, tmp_path: Path
):
    command = [
        sys.executable,
        "-c",
        "from readams import main; main()",
        "baselines",
        "--bundle",
        str(bundle),
        "--seed",
        "42",
        "--seed",
        "123",
        "--k",
        "1",
        "--half-life-days",
        "2",
        "--neighbors",
        "1",
        "--label-lag-minutes",
        "30",
        "--output",
    ]
    first, second = (
        tmp_path / "reports" / name for name in ("first.json", "second.json")
    )
    for path in (first, second):
        subprocess.run(
            [*command, str(path)], check=True, capture_output=True, text=True
        )
    assert first.read_bytes() == second.read_bytes()
    report = json.loads(first.read_text())
    assert report["config"] == {
        "k": 1,
        "half_life_days": 2.0,
        "neighbors": 1,
        "seeds": [42, 123],
        "label_lag_minutes": 30,
    }
    assert len(report["inputs_sha256"]) == 4
    assert "random_123" in report["validation"]["standard"]["overall"]["metrics"]
    exists = subprocess.run(
        [*command, str(first)], check=False, capture_output=True, text=True
    )
    assert exists.returncode == 2
    assert "already exists" in exists.stderr
    assert first.read_bytes() == second.read_bytes()


def test_factorization_cli_fits_and_uses_the_same_baseline_queries(
    bundle: Path, tmp_path: Path
):
    path = bundle / "standard/train.csv.gz"
    rows = pd.read_csv(path)
    earlier = rows["time_ms"].min() - 2
    extra = pd.DataFrame(
        [
            {
                "user_id": 1,
                "video_id": 5,
                "time_ms": earlier,
                "tab": 1,
                "label": 0,
                "is_rand": 0,
            },
            {
                "user_id": 2,
                "video_id": 6,
                "time_ms": earlier,
                "tab": 1,
                "label": 0,
                "is_rand": 0,
            },
        ]
    )
    pd.concat([rows, extra]).to_csv(path, index=False)
    reference = evaluate_baselines(
        bundle, BaselineConfig(k=1, seeds=(42,), label_lag_minutes=0)
    )
    output = tmp_path / "factorization.json"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from readams import main; main()",
            "factorization",
            "--bundle",
            str(bundle),
            "--seed",
            "42",
            "--k",
            "1",
            "--label-lag-minutes",
            "0",
            "--factors",
            "2",
            "--als-iterations",
            "2",
            "--bpr-epochs",
            "2",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(output.read_text())
    assert report["inputs_sha256"] == reference["inputs_sha256"]
    assert report["training"] == reference["training"]
    fitted = report["factorization"]["model_training"]
    assert fitted["implicit_als_42"]["factor_items"] == 3
    for source in ("exposed", "unobserved"):
        assert fitted[f"bpr_{source}_42"]["negative_source"] == source
        assert min(fitted[f"bpr_{source}_42"]["pairs_per_epoch"]) > 0
    for source in ("standard", "random"):
        validation = report["validation"][source]
        baseline = reference["validation"][source]
        assert validation["days"] == baseline["days"]
        actual = validation["overall"]["metrics"]
        assert {
            name: actual[name] for name in baseline["overall"]["metrics"]
        } == baseline["overall"]["metrics"]
