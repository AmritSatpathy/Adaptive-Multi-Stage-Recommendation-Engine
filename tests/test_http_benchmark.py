"""HTTP arrival scheduling and reported latency/deadline metrics."""

import pytest

pytest.importorskip("fastapi", reason="Install the serving extra")

from readams.policy.cascade import CascadeTrace
from readams.serving.benchmark import Arrival, HttpObservation, LoadConfig, summarize
from readams.serving.schema import RecommendationResponse


@pytest.mark.parametrize(
    ("pattern", "offsets"),
    [
        ("closed", [None] * 5),
        ("paced", [0, 0.01, 0.02, 0.03, 0.04]),
        ("burst", [0, 0, 0.02, 0.02, 0.04]),
    ],
)
def test_arrival_offsets(pattern, offsets):
    arrival = Arrival(2, pattern, 100)
    assert [arrival.offset(index) for index in range(5)] == offsets


@pytest.mark.parametrize(
    "invalid",
    [
        {"requests": 0},
        {"concurrency": (5,), "requests": 3},
        {"patterns": ("burst", "burst")},
        {"budgets_ms": (float("nan"),)},
        {"rate_rps": 0},
    ],
)
def test_invalid_load_plan(invalid):
    with pytest.raises(ValueError):
        LoadConfig(**invalid)


def test_http_misses_count_rejections_and_report_latency_at_each_boundary():
    trace = CascadeTrace(
        mode="adaptive",
        elapsed_ms=2,
        total_ms=3,
        estimated_total_ms=5,
        estimated_miss=True,
        actual_miss=False,
        stages_ms={"context": 1, "controller": 1},
        retrieval_profile=None,
        ranking_profile=None,
        reranking_profile=None,
        retrieved=0,
        ranked=0,
        rerank_prefix=0,
        retrieval_margin=None,
        prior_exposures=3,
        warm_user=True,
        exit="budget_fallback",
    )
    payload = RecommendationResponse(
        item_ids=[17],
        policy_version="budget-rules-v1",
        queue_ms=1,
        other_in_flight=1,
        trace=trace,
    )
    samples = [
        HttpObservation(200, 4, 4, 3.5, payload, None),
        HttpObservation(200, 8, 1, 7, payload, None),
        HttpObservation(503, 1, 0, 0.9, None, "HTTP 503"),
    ]
    report = summarize(samples, budget=5, elapsed_s=2)
    assert report["http_misses"] == 2
    assert report["arrival_miss_rate"] == 1
    assert report["successful_rps"] == 1
    assert report["within_budget_rps"] == 0.5
    assert report["http_roundtrip_ms"]["p50"] == 6
    assert report["engine_misses_among_successes"] == 0
    assert report["engine_estimated_misses_among_successes"] == 2
    assert report["stages"]["controller"]["calls"] == 2
    rejected = summarize(samples[2:], budget=5, elapsed_s=1)
    assert rejected["http_roundtrip_ms"]["p95"] is None
