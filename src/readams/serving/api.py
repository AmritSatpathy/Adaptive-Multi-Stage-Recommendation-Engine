"""FastAPI endpoints and bounded execution of the frozen cascade."""

import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from copy import copy
from os import getpid
from threading import local
from time import perf_counter_ns, time_ns

import faiss
import lightgbm
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from readams.policy.artifacts import PolicyInputs, PolicyModels, open_policy_models
from readams.policy.cascade import BudgetCascade, CascadeRequest
from readams.policy.controller import POLICY_VERSION

from .schema import (
    HealthResponse,
    RecommendationRequest,
    RecommendationResponse,
    fingerprint,
)


class _ServerTiming:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        received = perf_counter_ns()
        scope.setdefault("state", {})["received_ns"] = received

        async def timed_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                elapsed = (perf_counter_ns() - received) / 1_000_000
                message["headers"] = [
                    *message.get("headers", []),
                    (b"x-readams-server-ms", f"{elapsed:.6f}".encode()),
                ]
            await send(message)

        await self.app(scope, receive, timed_send)


class _ServingPool:
    """Own the worker slots and queue on the event loop."""

    def __init__(self, models: PolicyModels, slots: int, queue_capacity: int) -> None:
        self.minimum = models.replay.cutoffs_ms["validation"]
        self.slots = slots
        self.queue_capacity = queue_capacity
        self.pending = self.active = 0
        self.available = asyncio.Semaphore(slots)
        self.worker = local()
        model_text = models.stages.ranker.model_to_string()

        def initialize() -> None:
            faiss.omp_set_num_threads(models.stages.threads)
            stages = copy(models.stages)
            stages.ranker = lightgbm.Booster(model_str=model_text)
            self.worker.cascade = BudgetCascade(stages, models.cascade.controller)

        self.executor = ThreadPoolExecutor(max_workers=slots, initializer=initialize)

    def close(self) -> None:
        self.executor.shutdown()

    def infer(
        self, payload: RecommendationRequest, time_ms: int, received: int, peers: int
    ) -> RecommendationResponse:
        allowed = (
            np.array(payload.allowed_item_ids, dtype=np.int64)
            if payload.allowed_item_ids is not None
            else None
        )
        queue_ms = (perf_counter_ns() - received) / 1_000_000
        result = self.worker.cascade.recommend(
            CascadeRequest(
                payload.user_id,
                time_ms,
                payload.tab,
                payload.budget_ms,
                queue_ms,
                peers,
                allowed,
            ),
            payload.mode,
        )
        return RecommendationResponse(
            item_ids=result.item_ids.tolist(),
            policy_version=POLICY_VERSION,
            queue_ms=queue_ms,
            other_in_flight=peers,
            trace=result.trace,
        )

    async def recommend(
        self, payload: RecommendationRequest, received: int
    ) -> RecommendationResponse:
        time_ms = (
            payload.time_ms if payload.time_ms is not None else time_ns() // 1_000_000
        )
        if time_ms < self.minimum:
            raise HTTPException(
                422, detail="Request time precedes the frozen model cutoff"
            )
        if self.pending >= self.slots + self.queue_capacity:
            raise HTTPException(
                503, detail="Recommendation queue is full", headers={"Retry-After": "1"}
            )
        self.pending += 1
        try:
            await self.available.acquire()
        except asyncio.CancelledError:
            self.pending -= 1
            raise

        def complete(_future: asyncio.Future | None = None) -> None:
            self.pending -= 1
            self.active -= 1
            self.available.release()

        peers = self.active
        self.active += 1
        try:
            future = asyncio.get_running_loop().run_in_executor(
                self.executor,
                self.infer,
                payload,
                time_ms,
                received,
                peers,
            )
        except BaseException:
            complete()
            raise
        future.add_done_callback(complete)
        # A disconnected caller does not free its slot until synchronous inference stops.
        return await asyncio.shield(future)


def create_app(
    inputs: PolicyInputs, *, slots: int = 2, queue_capacity: int = 16
) -> FastAPI:
    if (
        type(slots) is not int
        or slots <= 0
        or type(queue_capacity) is not int
        or queue_capacity < 0
    ):
        raise ValueError("Slots must be positive and queue capacity nonnegative")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        start = perf_counter_ns()
        with open_policy_models(inputs, with_validation=False) as models:
            pool = _ServingPool(models, slots, queue_capacity)
            app.state.ready = HealthResponse(
                status="ready",
                policy_version=POLICY_VERSION,
                bundle_sha256=fingerprint(models.hashes),
                catalogue_items=len(models.stages.index),
                min_time_ms=pool.minimum,
                model_threads=models.stages.threads,
                slots=slots,
                queue_capacity=queue_capacity,
                pid=getpid(),
                load_ms=(perf_counter_ns() - start) / 1_000_000,
            )
            app.state.pool = pool
            try:
                yield
            finally:
                app.state.ready = None
                app.state.pool = None
                pool.close()

    app = FastAPI(title="Adaptive recommendation API", lifespan=lifespan)
    app.add_middleware(_ServerTiming)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        _request: Request, error: RequestValidationError
    ) -> JSONResponse:
        # Validation errors can contain non-finite inputs that JSON cannot represent.
        details = [
            {key: issue[key] for key in ("loc", "msg", "type")}
            for issue in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        state = getattr(request.app.state, "ready", None)
        if state is None:
            raise HTTPException(503, detail="Model bundle is unavailable")
        return state

    @app.post("/recommend", response_model=RecommendationResponse)
    async def recommend(
        payload: RecommendationRequest, request: Request
    ) -> RecommendationResponse:
        pool = getattr(request.app.state, "pool", None)
        if pool is None:
            raise HTTPException(503, detail="Model bundle is unavailable")
        return await pool.recommend(payload, request.state.received_ns)

    return app
