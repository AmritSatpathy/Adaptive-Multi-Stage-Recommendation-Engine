"""Run a traced recommendation request against fixed or adaptive stage widths."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import perf_counter_ns
from typing import Protocol, TypeVar

import numpy as np

from readams.retrieval.baselines import ItemIds, Scores

from .controller import (
    DEFAULT_RETURN_COUNT,
    BudgetController,
    Mode,
    Profile,
    ProfileName,
)

T = TypeVar("T")


@dataclass(frozen=True)
class CascadeRequest:
    user_id: int
    time_ms: int
    tab: int
    budget_ms: float
    queued_ms: float = 0.0
    in_flight: int = 0
    allowed_item_ids: ItemIds | None = None

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or not 0 <= value < 2**63
            for value in (self.user_id, self.time_ms, self.tab, self.in_flight)
        ):
            raise ValueError(
                "Request IDs, time, surface and load must be nonnegative integers"
            )
        if (
            not isfinite(self.budget_ms)
            or self.budget_ms <= 0
            or not isfinite(self.queued_ms)
            or self.queued_ms < 0
        ):
            raise ValueError("Budget must be positive and queue time nonnegative")
        ids = self.allowed_item_ids
        if ids is not None and (
            ids.ndim != 1 or ids.dtype != np.int64 or (ids < 0).any()
        ):
            raise ValueError(
                "Allowed item IDs must be a one-dimensional nonnegative int64 array"
            )


@dataclass(frozen=True)
class UserContext:
    encoded_user: int
    prior_exposures: int

    @property
    def warm(self) -> bool:
        return self.encoded_user > 0 and self.prior_exposures > 0


@dataclass(frozen=True)
class Candidates:
    ids: ItemIds
    scores: Scores


class CascadeStages(Protocol):
    def context(self, request: CascadeRequest) -> UserContext: ...
    def retrieve(
        self, request: CascadeRequest, user: UserContext, profile: Profile
    ) -> Candidates: ...
    def rank(
        self, request: CascadeRequest, candidates: Candidates, width: int
    ) -> Candidates: ...
    def rerank(self, candidates: Candidates, width: int, k: int) -> ItemIds: ...
    def fallback(self, request: CascadeRequest, k: int) -> ItemIds: ...


@dataclass(frozen=True)
class CascadeTrace:
    mode: Mode
    elapsed_ms: float
    total_ms: float
    estimated_total_ms: float
    estimated_miss: bool
    actual_miss: bool
    stages_ms: dict[str, float]
    retrieval_profile: ProfileName | None
    ranking_profile: ProfileName | None
    reranking_profile: ProfileName | None
    retrieved: int
    ranked: int
    rerank_prefix: int
    retrieval_margin: float | None
    prior_exposures: int
    warm_user: bool
    exit: str


@dataclass(frozen=True)
class CascadeResult:
    item_ids: ItemIds
    trace: CascadeTrace


def boundary_margin(scores: Scores, k: int) -> float:
    """Normalize the gap at the output boundary by the retrieved score range."""
    if len(scores) <= k or scores[0] <= scores[-1]:
        return 0.0
    return float((scores[k - 1] - scores[k]) / (scores[0] - scores[-1]))


class BudgetCascade:
    def __init__(
        self,
        stages: CascadeStages,
        controller: BudgetController,
        *,
        clock_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        self.stages = stages
        self.controller = controller
        self.clock_ns = clock_ns

    def recommend(self, request: CascadeRequest, mode: Mode) -> CascadeResult:
        if mode not in ("fast", "balanced", "quality", "adaptive"):
            raise ValueError("Unknown cascade mode")
        start = self.clock_ns()
        stages_ms: dict[str, float] = {}
        k = DEFAULT_RETURN_COUNT
        adaptive = mode == "adaptive"

        def elapsed() -> float:
            return (self.clock_ns() - start) / 1_000_000

        def remaining() -> float:
            return request.budget_ms - request.queued_ms - elapsed()

        def measure(stage: str, operation: Callable[[], T]) -> T:
            begin = self.clock_ns()
            result = operation()
            duration = (self.clock_ns() - begin) / 1_000_000
            stages_ms[stage] = stages_ms.get(stage, 0.0) + duration
            return result

        user = measure("context", lambda: self.stages.context(request))
        prior_elapsed = elapsed()
        admission = measure(
            "controller",
            lambda: self.controller.admit(
                mode,
                remaining_ms=remaining(),
                in_flight=request.in_flight,
                warm=user.warm,
                history_count=user.prior_exposures,
            ),
        )
        estimated = prior_elapsed + request.queued_ms + admission.expected_remaining_ms
        retrieve = admission.profile
        rank = rerank = None
        retrieved = ranked = rerank_prefix = 0
        margin = None

        def finish(ids: ItemIds, reason: str) -> CascadeResult:
            wall = elapsed()
            total = wall + request.queued_ms
            return CascadeResult(
                ids,
                CascadeTrace(
                    mode=mode,
                    elapsed_ms=wall,
                    total_ms=total,
                    estimated_total_ms=estimated,
                    estimated_miss=estimated > request.budget_ms,
                    actual_miss=total > request.budget_ms,
                    stages_ms=stages_ms,
                    retrieval_profile=retrieve.name if retrieve else None,
                    ranking_profile=rank.name if rank else None,
                    reranking_profile=rerank.name if rerank else None,
                    retrieved=retrieved,
                    ranked=ranked,
                    rerank_prefix=rerank_prefix,
                    retrieval_margin=margin,
                    prior_exposures=user.prior_exposures,
                    warm_user=user.warm,
                    exit=reason,
                ),
            )

        if retrieve is None:
            ids = measure("fallback", lambda: self.stages.fallback(request, k))
            return finish(ids, "cold_start" if not user.warm else "budget_fallback")

        candidates = measure(
            "retrieval", lambda: self.stages.retrieve(request, user, retrieve)
        )
        retrieved = len(candidates.ids)
        if not retrieved:
            ids = measure("fallback", lambda: self.stages.fallback(request, k))
            return finish(ids, "empty_retrieval")
        if adaptive and retrieved < 2:
            return finish(candidates.ids[:k], "retrieval")

        if adaptive:

            def rank_decision() -> tuple[float, Profile | None]:
                gap = boundary_margin(candidates.scores, k)
                return gap, self.controller.downstream(
                    "ranking",
                    retrieve,
                    remaining_ms=remaining(),
                    in_flight=request.in_flight,
                    high_margin=gap >= 0.2,
                )

            margin, rank = measure("controller", rank_decision)
        else:
            rank = retrieve
        if rank is None:
            return finish(candidates.ids[:k], "retrieval")

        candidates = measure(
            "ranking", lambda: self.stages.rank(request, candidates, rank.rank)
        )
        ranked = len(candidates.ids)
        if ranked < 2:
            return finish(candidates.ids[:k], "ranking")
        if adaptive:
            rerank = measure(
                "controller",
                lambda: self.controller.downstream(
                    "reranking",
                    rank,
                    remaining_ms=remaining(),
                    in_flight=request.in_flight,
                ),
            )
        else:
            rerank = rank
        if rerank is None:
            return finish(candidates.ids[:k], "ranking")

        rerank_prefix = min(rerank.rerank, ranked)
        ids = measure(
            "reranking", lambda: self.stages.rerank(candidates, rerank.rerank, k)
        )
        return finish(ids, "reranking")
