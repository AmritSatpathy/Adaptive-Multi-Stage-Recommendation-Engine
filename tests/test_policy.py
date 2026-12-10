"""Deterministic budget boundaries, load decisions and stage execution."""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from readams.policy.cascade import (
    BudgetCascade,
    Candidates,
    CascadeRequest,
    UserContext,
    boundary_margin,
)
from readams.policy.controller import PROFILES, BudgetController, StageCosts


@pytest.fixture
def controller() -> BudgetController:
    return BudgetController(
        {
            "fast": StageCosts(1, 1, 0.5),
            "balanced": StageCosts(2, 2, 1),
            "quality": StageCosts(3, 3, 2),
        },
        0.25,
    )


def test_admission_budget_boundaries_load_and_history(controller):
    def admit(remaining_ms, *, in_flight=0, history_count=5, warm=True):
        return controller.admit(
            "adaptive",
            remaining_ms=remaining_ms,
            in_flight=in_flight,
            history_count=history_count,
            warm=warm,
        )

    assert admit(8.25).profile == PROFILES[2]
    assert admit(8.249).profile == PROFILES[1]
    assert admit(8.25, history_count=4).profile == PROFILES[1]
    assert admit(8.25, in_flight=2).profile == PROFILES[1]
    assert admit(5.25).profile == PROFILES[1]
    assert admit(5.249).profile == PROFILES[0]
    assert admit(1.25).profile == PROFILES[0]
    assert admit(1.25).expected_remaining_ms == 1.25
    assert admit(1.249).profile is None
    assert admit(100, warm=False).profile is None


def test_later_choices_check_elapsed_budget_and_retrieval_confidence(controller):
    assert (
        controller.downstream("ranking", PROFILES[2], remaining_ms=3.25, in_flight=0)
        == PROFILES[2]
    )
    assert (
        controller.downstream(
            "ranking", PROFILES[2], remaining_ms=3.25, in_flight=0, high_margin=True
        )
        == PROFILES[1]
    )
    assert (
        controller.downstream("ranking", PROFILES[2], remaining_ms=1.25, in_flight=0)
        == PROFILES[0]
    )
    assert (
        controller.downstream("ranking", PROFILES[2], remaining_ms=1.249, in_flight=0)
        is None
    )
    assert (
        controller.downstream("reranking", PROFILES[1], remaining_ms=1.25, in_flight=2)
        == PROFILES[0]
    )
    assert boundary_margin(np.ones(20), 10) == 0
    assert boundary_margin(np.arange(10, dtype=float), 10) == 0
    assert boundary_margin(np.r_[np.ones(10), np.zeros(20)], 10) == 1


@dataclass
class Clock:
    ns: int = 0

    def __call__(self) -> int:
        return self.ns

    def advance(self, ms: float) -> None:
        self.ns += round(ms * 1_000_000)


class Stages:
    def __init__(self, clock):
        self.clock = clock
        self.calls = []
        self.retrieve_ms = 1.5
        self.rank_ms = 1.0
        self.confident = False
        self.retrieval_count = None

    def context(self, request):
        self.clock.advance(0.1)
        return UserContext(request.user_id, 8 if request.user_id else 0)

    def retrieve(self, request, user, profile):
        self.calls.append(("retrieve", profile.retrieve, profile.ef_search))
        self.clock.advance(self.retrieve_ms)
        ids = np.arange(profile.retrieve, dtype=np.int64)[: self.retrieval_count]
        scores = (ids < 10).astype(float) if self.confident else -ids.astype(float)
        return Candidates(ids, scores)

    def rank(self, request, candidates, width):
        self.calls.append(("rank", width))
        self.clock.advance(self.rank_ms)
        return Candidates(candidates.ids[:width][::-1], candidates.scores[:width])

    def rerank(self, candidates, width, k):
        self.calls.append(("rerank", width, k))
        self.clock.advance(0.5)
        return candidates.ids[:k][::-1]

    def fallback(self, request, k):
        self.calls.append(("fallback", k))
        self.clock.advance(0.1)
        if request.allowed_item_ids is not None:
            return request.allowed_item_ids[:k]
        return np.arange(10, dtype=np.int64) + 100


@pytest.fixture
def cascade(controller):
    clock = Clock()
    stages = Stages(clock)
    return BudgetCascade(stages, controller, clock_ns=clock), stages


@pytest.mark.parametrize("profile", PROFILES, ids=lambda profile: profile.name)
def test_fixed_profiles_execute_configured_work_and_record_actual_misses(
    cascade, profile
):
    engine, stages = cascade
    response = engine.recommend(CascadeRequest(1, 100, 0, 1.0, 0.2), profile.name)
    assert stages.calls == [
        ("retrieve", profile.retrieve, profile.ef_search),
        ("rank", profile.rank),
        ("rerank", profile.rerank, 10),
    ]
    trace = response.trace
    assert trace.estimated_miss and trace.actual_miss
    assert trace.total_ms == pytest.approx(3.3)
    assert trace.stages_ms == {
        "context": 0.1,
        "controller": 0,
        "retrieval": 1.5,
        "ranking": 1,
        "reranking": 0.5,
    }
    assert len(response.item_ids) == 10


def test_adaptive_retrieval_and_ranking_respond_to_queue_and_confidence(cascade):
    engine, stages = cascade
    stages.confident = True
    response = engine.recommend(
        CascadeRequest(1, 100, 0, 8.5, queued_ms=0.5, in_flight=1), "adaptive"
    )
    assert stages.calls == [("retrieve", 300, 384), ("rank", 50), ("rerank", 20, 10)]
    assert response.trace.retrieval_margin == 1
    assert response.trace.retrieval_profile == "balanced"
    assert response.trace.ranking_profile == "fast"
    assert response.trace.total_ms == pytest.approx(3.6)


def test_adaptive_preserves_retrieval_result_when_retrieval_overruns(cascade):
    engine, stages = cascade
    stages.retrieve_ms = 6
    response = engine.recommend(
        CascadeRequest(1, 100, 0, 6, queued_ms=0.25), "adaptive"
    )
    assert stages.calls == [("retrieve", 300, 384)]
    assert response.trace.exit == "retrieval"
    assert not response.trace.estimated_miss
    assert response.trace.actual_miss
    np.testing.assert_array_equal(response.item_ids, np.arange(10))


def test_adaptive_preserves_ranked_result_when_ranking_consumes_headroom(cascade):
    engine, stages = cascade
    stages.rank_ms = 4.1
    response = engine.recommend(CascadeRequest(1, 100, 0, 6), "adaptive")
    assert stages.calls == [("retrieve", 300, 384), ("rank", 150)]
    assert response.trace.exit == "ranking"
    assert not response.trace.actual_miss
    assert response.trace.reranking_profile is None
    np.testing.assert_array_equal(response.item_ids, np.arange(149, 139, -1))


def test_budget_and_cold_fallback_honor_the_candidate_allow_list(cascade):
    engine, stages = cascade
    request = CascadeRequest(
        1, 100, 0, 1.35, queued_ms=0.01, allowed_item_ids=np.array([7, 9])
    )
    tight = engine.recommend(request, "adaptive")
    cold = engine.recommend(replace(request, user_id=0, budget_ms=10), "quality")
    assert stages.calls == [("fallback", 10), ("fallback", 10)]
    assert tight.trace.exit == "budget_fallback"
    assert cold.trace.exit == "cold_start"
    np.testing.assert_array_equal(tight.item_ids, [7, 9])
    np.testing.assert_array_equal(cold.item_ids, [7, 9])


def test_tiny_retrieval_skips_optional_stages_and_empty_retrieval_falls_back(cascade):
    engine, stages = cascade
    request = CascadeRequest(1, 100, 0, 10)
    stages.retrieval_count = 1
    one = engine.recommend(request, "adaptive")
    assert one.trace.exit == "retrieval"
    assert one.item_ids.tolist() == [0]
    stages.retrieval_count = 0
    empty = engine.recommend(request, "adaptive")
    assert empty.trace.exit == "empty_retrieval"
    assert stages.calls == [
        ("retrieve", 1000, 1024),
        ("retrieve", 1000, 1024),
        ("fallback", 10),
    ]


@pytest.mark.parametrize(
    "invalid",
    [
        {"budget_ms": 0},
        {"budget_ms": float("inf")},
        {"queued_ms": -1},
        {"in_flight": -1},
        {"tab": -1},
        {"allowed_item_ids": np.array([-1])},
    ],
)
def test_invalid_requests_fail_during_validation(invalid):
    with pytest.raises(ValueError):
        CascadeRequest(
            **({"user_id": 1, "time_ms": 100, "tab": 0, "budget_ms": 1} | invalid)
        )
