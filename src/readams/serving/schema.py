"""Request, response and artifact identity contracts for HTTP clients."""

import json
from hashlib import sha256
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from readams.policy.cascade import CascadeTrace
from readams.policy.controller import Mode

RawID = Annotated[int, Field(strict=True, ge=0, lt=2**63)]


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    user_id: RawID
    time_ms: RawID | None = None
    tab: RawID = 0
    mode: Mode = "adaptive"
    budget_ms: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 16.0
    allowed_item_ids: Annotated[list[RawID], Field(max_length=10_000)] | None = None


class RecommendationResponse(BaseModel):
    item_ids: list[int]
    policy_version: str
    queue_ms: float
    other_in_flight: int
    trace: CascadeTrace


class HealthResponse(BaseModel):
    status: str
    policy_version: str
    bundle_sha256: str
    catalogue_items: int
    min_time_ms: int
    model_threads: int
    slots: int
    queue_capacity: int
    pid: int
    load_ms: float


def fingerprint(hashes: dict[str, object]) -> str:
    """Stable identity for the models, data and calibrated policy."""
    return sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
