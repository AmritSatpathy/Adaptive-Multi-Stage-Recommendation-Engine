"""Reproducible split, target, and development sampling settings."""

import math
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import blake2b
from pathlib import Path

from .schema import BINARY_OUTCOMES

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def timestamp_ms(value: str) -> int:
    instant = datetime.fromisoformat(value)
    if instant.utcoffset() is None or instant.microsecond % 1000:
        raise ValueError(
            "Split cutoffs require an explicit UTC offset and millisecond precision"
        )
    return (instant - EPOCH) // timedelta(milliseconds=1)


@dataclass(frozen=True)
class PreparationConfig:
    target: str
    validation_start: str
    test_start: str
    seed: int = 42
    user_sample_fraction: float = 1.0

    def __post_init__(self) -> None:
        if self.target not in BINARY_OUTCOMES:
            raise ValueError(f"target must be one of {', '.join(BINARY_OUTCOMES)}")
        if self.validation_ms >= self.test_ms:
            raise ValueError("validation_start must precede test_start")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be a nonnegative 64-bit integer")
        if type(self.user_sample_fraction) not in (int, float) or not (
            math.isfinite(self.user_sample_fraction)
            and 0 < self.user_sample_fraction <= 1
        ):
            raise ValueError("user_sample_fraction must belong to (0, 1]")

    @property
    def validation_ms(self) -> int:
        return timestamp_ms(self.validation_start)

    @property
    def test_ms(self) -> int:
        return timestamp_ms(self.test_start)

    @classmethod
    def from_toml(cls, path: Path) -> "PreparationConfig":
        with path.open("rb") as source:
            return cls(**tomllib.load(source))

    def includes_user(self, user_id: int) -> bool:
        if self.user_sample_fraction == 1:
            return True
        digest = blake2b(
            int(user_id).to_bytes(8, "little"),
            key=self.seed.to_bytes(8, "little"),
            digest_size=8,
        ).digest()
        return int.from_bytes(digest, "little") < self.user_sample_fraction * 2**64
