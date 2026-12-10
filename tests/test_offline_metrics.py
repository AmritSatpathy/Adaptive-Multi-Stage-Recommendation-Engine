"""Offline study formulas, pairing and candidate provenance."""

from math import log2

import numpy as np
import pandas as pd
import pytest

from readams.data.config import timestamp_ms
from readams.data.schema import DAY_MS
from readams.evaluation.offline_metrics import (
    list_quality,
    paired_p95_interval,
    paired_user_interval,
    pareto_frontier,
)
from readams.evaluation.study_samples import study_queries


def test_binary_metrics_use_all_known_positives_and_penalize_unfilled_precision():
    scores = list_quality(np.array([9, 2, 7]), {2, 7, 20}, 4)
    assert scores.recall == pytest.approx(2 / 3)
    assert scores.precision == 0.5
    assert scores.reciprocal_rank == 0.5
    assert scores.hit_rate == 1
    assert scores.ndcg == pytest.approx((1 / log2(3) + 0.5) / (1 + 1 / log2(3) + 0.5))
    assert list_quality(np.array([], dtype=np.int64), {2}, 3) == (0, 0, 0, 0, 0)
    assert list_quality(np.array([9, 2]), {2}, 1).hit_rate == 0
    with pytest.raises(ValueError, match="distinct"):
        list_quality(np.array([2, 2]), {2}, 3)
    with pytest.raises(ValueError, match="at least one"):
        list_quality(np.array([2]), set(), 3)


def test_user_bootstrap_resamples_whole_clusters_with_query_weights():
    users = np.array([1, 1, 2])
    left, right = np.array([1.0, 1.0, 0.0]), np.zeros(3)
    draws = 64
    rng = np.random.default_rng(42)
    chosen = rng.integers(2, size=(draws, 2))
    expected = []
    for draw in chosen:
        positions = np.concatenate([np.flatnonzero(users == user + 1) for user in draw])
        expected.append(left[positions].mean())
    interval = paired_user_interval(
        users, left, right, draws, np.random.default_rng(42)
    )
    assert interval == pytest.approx(np.percentile(expected, [2.5, 97.5]))
    assert paired_user_interval(users[:2], left[:2], right[:2], draws, rng) is None


def test_latency_interval_uses_paired_whole_trial_percentiles():
    groups = np.array([42, 42, 123, 123])
    baseline = np.array([2.0, 4.0, 1.0, 10.0])
    left = baseline + 0.5
    rng = np.random.default_rng(42)
    assert paired_p95_interval(groups, left, baseline, 100, rng) == pytest.approx(
        [0.5, 0.5]
    )
    assert paired_p95_interval(groups[:2], left[:2], baseline[:2], 100, rng) is None


def test_pareto_keeps_equal_points_and_removes_dominated_results():
    assert pareto_frontier(
        {
            "fast": (1, 0.4),
            "lower": (1, 0.3),
            "same_quality": (2, 0.4),
            "adaptive": (3, 0.6),
            "balanced": (3, 0.6),
            "quality": (4, 0.7),
        }
    ) == ["fast", "adaptive", "balanced", "quality"]
    assert pareto_frontier({}) == []


def test_sampled_candidates_exclude_observed_negatives_and_trials_do_not_overlap():
    lower = timestamp_ms("2022-04-24T00:00:00+08:00")
    raw = []
    for user in (1, 2, 3, 4):
        raw.extend(
            (user, item, lower + 100, 1, 0, label)
            for item, label in [(2, 1), (3, 0), (99, 1)]
        )
    raw.append((9, 99, lower + 100, 1, 0, 1))
    # A moment before the phase is excluded even if the user otherwise qualifies.
    raw.append((1, 4, lower - 1, 1, 0, 1))
    rows = pd.DataFrame(
        raw, columns=["user_id", "video_id", "time_ms", "tab", "is_rand", "label"]
    )
    catalogue = np.array([2, 3, 4, 5, 6])
    queries, audit = study_queries(
        rows, catalogue, lower, lower + DAY_MS, (42, 123), 10
    )
    repeat, repeated_audit = study_queries(
        rows, catalogue, lower, lower + DAY_MS, (42, 123), 10
    )
    assert queries == repeat and audit == repeated_audit
    assert len(queries) == 4
    assert len({q.user_id for q in queries}) == 4
    assert [q.seed for q in queries] == [42, 42, 123, 123]
    assert audit["positive_windows_outside_index"] == 1
    assert audit["sampled_observed_positives"] == 8
    assert audit["sampled_indexed_positives"] == 4
    for query in queries:
        assert query.index_cohort == "some_positives_outside_index"
        assert query.logged_candidates.tolist() == [2, 3]
        sampled = query.sampled_candidates(catalogue, 2)
        assert len(sampled) == len(set(sampled)) == 3
        assert set(sampled) - {2} <= {4, 5, 6}
        assert sampled.tolist() == query.sampled_candidates(catalogue, 2).tolist()
