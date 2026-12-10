"""Test actual ASGI admission under a held inference slot."""

import asyncio
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="Install the serving extra")
pytest.importorskip("torch", reason="Install the torch-cpu extra")
pytest.importorskip("lightgbm", reason="Install the ranking extra")
pytest.importorskip("faiss", reason="Install the faiss extra")

from httpx import ASGITransport, AsyncClient

from readams.policy.cascade import BudgetCascade, UserContext
from readams.policy.controller import BudgetController, StageCosts
from readams.serving import api


def test_bounded_queue_rejects_overload_and_recovers(monkeypatch):
    entered, release = Event(), Event()

    class Stages:
        threads = 1
        index = (7,)
        ranker = SimpleNamespace(model_to_string=lambda: "dummy")

        def context(self, _request):
            return UserContext(0, 0)

        def fallback(self, _request, _k):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test did not release inference")
            return np.array([7], dtype=np.int64)

    stages = Stages()
    controller = BudgetController(
        {name: StageCosts(1, 1, 1) for name in ("fast", "balanced", "quality")}, 0.1
    )

    @contextmanager
    def models(_inputs, *, with_validation):
        assert not with_validation
        yield SimpleNamespace(
            replay=SimpleNamespace(cutoffs_ms={"validation": 10}),
            stages=stages,
            cascade=BudgetCascade(stages, controller),
            hashes={"fake": "fixture"},
        )

    monkeypatch.setattr(api, "open_policy_models", models)
    monkeypatch.setattr(api.lightgbm, "Booster", lambda **kwargs: stages.ranker)
    app = api.create_app(None, slots=1, queue_capacity=0)

    async def settled(task):
        # Poll completion so the in-process ASGI transport does not need socket wakeups.
        async with asyncio.timeout(5):
            while not task.done():
                await asyncio.sleep(0.01)
        return task.result()

    async def exercise():
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.get("/health")).status_code == 503
            async with app.router.lifespan_context(app):
                first = asyncio.create_task(
                    client.post("/recommend", json={"user_id": 1, "time_ms": 10})
                )
                try:
                    async with asyncio.timeout(5):
                        while not entered.is_set():
                            await asyncio.sleep(0.01)
                    overload = await client.post(
                        "/recommend", json={"user_id": 2, "time_ms": 10}
                    )
                    assert overload.status_code == 503
                    assert overload.headers["retry-after"] == "1"
                    assert overload.json()["detail"] == "Recommendation queue is full"
                finally:
                    release.set()
                assert (await settled(first)).json()["item_ids"] == [7]
                recovered = await settled(
                    asyncio.create_task(
                        client.post("/recommend", json={"user_id": 2, "time_ms": 10})
                    )
                )
                assert recovered.status_code == 200
            assert (await client.get("/health")).status_code == 503

    asyncio.run(exercise())
