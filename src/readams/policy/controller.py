"""Pure staged decisions using measured cost estimates and request headroom."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from types import MappingProxyType
from typing import Literal

ProfileName = Literal["fast", "balanced", "quality"]
Mode = Literal["fast", "balanced", "quality", "adaptive"]
Stage = Literal["ranking", "reranking"]
POLICY_VERSION = "budget-rules-v1"


@dataclass(frozen=True)
class Profile:
    name: ProfileName
    retrieve: int
    rank: int
    rerank: int
    ef_search: int


PROFILES = (
    Profile("fast", 100, 50, 20, 128),
    Profile("balanced", 300, 150, 50, 384),
    Profile("quality", 1000, 500, 100, 1024),
)
DEFAULT_RETURN_COUNT = 10


@dataclass(frozen=True)
class StageCosts:
    retrieval: float
    ranking: float
    reranking: float

    def __post_init__(self) -> None:
        if any(
            not isfinite(cost) or cost <= 0
            for cost in (self.retrieval, self.ranking, self.reranking)
        ):
            raise ValueError("Stage cost estimates must be finite and positive")

    @property
    def total(self) -> float:
        return self.retrieval + self.ranking + self.reranking


@dataclass(frozen=True)
class Admission:
    profile: Profile | None
    expected_remaining_ms: float


class BudgetController:
    """The core rules accept elapsed time and load as inputs for deterministic tests."""

    def __init__(
        self,
        costs: Mapping[ProfileName, StageCosts],
        reserve_ms: float,
        profiles: tuple[Profile, ...] = PROFILES,
    ) -> None:
        if tuple(profile.name for profile in profiles) != (
            "fast",
            "balanced",
            "quality",
        ):
            raise ValueError(
                "Expected fast, balanced and quality profiles in that order"
            )
        if set(costs) != {profile.name for profile in profiles}:
            raise ValueError("Every profile requires stage cost estimates")
        if not isfinite(reserve_ms) or reserve_ms < 0:
            raise ValueError("The decision reserve must be finite and nonnegative")
        for profile in profiles:
            widths = (profile.retrieve, profile.rank, profile.rerank, profile.ef_search)
            if any(type(width) is not int or width <= 0 for width in widths) or not (
                profile.retrieve
                >= profile.rank
                >= profile.rerank
                >= DEFAULT_RETURN_COUNT
                and profile.retrieve <= profile.ef_search < 2**31
            ):
                raise ValueError(
                    "Profile widths must be ordered and fit the return count"
                )
        for lower, upper in pairwise(profiles):
            if not (
                lower.retrieve <= upper.retrieve
                and lower.rank <= upper.rank
                and lower.rerank <= upper.rerank
                and lower.ef_search <= upper.ef_search
            ):
                raise ValueError("Profile widths and search effort must grow by tier")
        self.profiles = profiles
        self.costs = MappingProxyType(dict(costs))
        self.reserve_ms = reserve_ms

    def _project(self, work_ms: float, in_flight: int) -> float:
        return self.reserve_ms + work_ms * (1 + 0.2 * in_flight)

    def admit(
        self,
        mode: Mode,
        *,
        remaining_ms: float,
        in_flight: int,
        warm: bool,
        history_count: int,
    ) -> Admission:
        if not warm:
            return Admission(None, self.reserve_ms)
        if mode != "adaptive":
            profile = next(profile for profile in self.profiles if profile.name == mode)
            return Admission(
                profile, self._project(self.costs[profile.name].total, in_flight)
            )
        ceiling = 1 if history_count < 5 else 2
        for profile in reversed(self.profiles[: ceiling + 1]):
            estimate = self._project(self.costs[profile.name].total, in_flight)
            if estimate <= remaining_ms:
                return Admission(profile, estimate)
        fast = self.profiles[0]
        estimate = self._project(self.costs[fast.name].retrieval, in_flight)
        if estimate <= remaining_ms:
            return Admission(fast, estimate)
        return Admission(None, self.reserve_ms)

    def downstream(
        self,
        stage: Stage,
        ceiling: Profile,
        *,
        remaining_ms: float,
        in_flight: int,
        high_margin: bool = False,
    ) -> Profile | None:
        last = self.profiles.index(ceiling)
        if stage == "ranking" and high_margin:
            last = max(0, last - 1)
        for profile in reversed(self.profiles[: last + 1]):
            if (
                self._project(getattr(self.costs[profile.name], stage), in_flight)
                <= remaining_ms
            ):
                return profile
        return None
