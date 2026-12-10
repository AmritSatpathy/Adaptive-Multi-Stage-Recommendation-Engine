"""Generate matched, real HTTP load against a local readams process."""

import asyncio
import json
import platform
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import product
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import httpx
import numpy as np
import psutil
import uvicorn
from fastapi import __version__ as fastapi_version

from readams.evaluation.baselines import _sha256
from readams.policy.controller import Mode

from .schema import HealthResponse, RecommendationResponse, fingerprint

Pattern = Literal["closed", "paced", "burst"]


@dataclass(frozen=True)
class LoadConfig:
    concurrency: tuple[int, ...] = (1, 4, 8)
    patterns: tuple[Pattern, ...] = ("closed", "paced", "burst")
    budgets_ms: tuple[float, ...] = (8.0, 16.0, 32.0)
    modes: tuple[Mode, ...] = ("fast", "adaptive")
    requests: int = 120
    rate_rps: float = 120.0
    seed: int = 42

    def __post_init__(self) -> None:
        if (
            type(self.requests) is not int
            or self.requests <= 0
            or type(self.seed) is not int
            or self.seed < 0
        ):
            raise ValueError("Request count must be positive and seed nonnegative")
        if not isfinite(self.rate_rps) or self.rate_rps <= 0:
            raise ValueError("Offered rate must be finite and positive")
        for values in (self.concurrency, self.patterns, self.budgets_ms, self.modes):
            if not values or len(set(values)) != len(values):
                raise ValueError("Each sweep dimension must contain distinct settings")
        if any(
            type(c) is not int or not 1 <= c <= self.requests for c in self.concurrency
        ):
            raise ValueError(
                "Client concurrency must be between one and the request count"
            )
        if any(
            pattern not in ("closed", "paced", "burst") for pattern in self.patterns
        ):
            raise ValueError("Unknown HTTP arrival pattern")
        if any(
            mode not in ("fast", "balanced", "quality", "adaptive")
            for mode in self.modes
        ):
            raise ValueError("Unknown recommendation mode")
        if any(not isfinite(budget) or budget <= 0 for budget in self.budgets_ms):
            raise ValueError("Every budget must be finite and positive")


@dataclass(frozen=True)
class WorkloadQuery:
    user_id: int
    time_ms: int
    tab: int


@dataclass(frozen=True)
class Arrival:
    concurrency: int
    pattern: Pattern
    rate_rps: float

    def offset(self, index: int) -> float | None:
        if self.pattern == "closed":
            return None
        if self.pattern == "burst":
            index -= index % self.concurrency
        return index / self.rate_rps


@dataclass(frozen=True)
class HttpObservation:
    status: int
    roundtrip_ms: float
    scheduling_delay_ms: float
    server_ms: float | None
    response: RecommendationResponse | None
    error: str | None

    @property
    def ok(self) -> bool:
        return self.response is not None


def _workload(
    study_dir: Path, config: LoadConfig
) -> tuple[list[WorkloadQuery], str, str]:
    report_path = study_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("phase") != "validation":
        raise ValueError("The HTTP workload requires a validation study report")
    trace = study_dir / "trace.jsonl"
    if _sha256(trace) != report.get("trace_sha256"):
        raise ValueError("The validation trace does not match its report digest")
    queries = {}
    with trace.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["protocol"] == "catalogue_budget":
                query = WorkloadQuery(row["user_id"], row["time_ms"], row["tab"])
                queries[query] = None
    if not queries:
        raise ValueError("The validation study contains no catalogue requests")
    rng = np.random.default_rng(config.seed)
    pool = list(queries)
    order = rng.choice(
        len(pool), size=config.requests, replace=config.requests > len(pool)
    )
    return (
        [pool[i] for i in order],
        fingerprint(report["inputs_sha256"]),
        _sha256(report_path),
    )


def _percentiles(values: Iterable[float]) -> dict[str, float | None]:
    samples = list(values)
    keys = ("p50", "p95", "p99")
    if not samples:
        return dict.fromkeys(keys)
    return dict(zip(keys, np.percentile(samples, (50, 95, 99)).tolist(), strict=True))


def summarize(
    samples: list[HttpObservation], budget: float, elapsed_s: float
) -> dict[str, object]:
    successful = [row for row in samples if row.ok]
    responses = [row.response for row in successful if row.response is not None]
    stages: dict[str, list[float]] = {}
    for response in responses:
        for stage, value in response.trace.stages_ms.items():
            stages.setdefault(stage, []).append(value)
    rtt_miss = sum(not row.ok or row.roundtrip_ms > budget for row in samples)
    arrival_miss = sum(
        not row.ok or row.roundtrip_ms + row.scheduling_delay_ms > budget
        for row in samples
    )
    return {
        "attempted": len(samples),
        "successful": len(successful),
        "status_counts": dict(Counter(row.status for row in samples)),
        "error_counts": dict(
            Counter(row.error for row in samples if row.error is not None)
        ),
        "elapsed_s": elapsed_s,
        "attempted_rps": len(samples) / elapsed_s,
        "successful_rps": len(successful) / elapsed_s,
        "within_budget_rps": (len(samples) - rtt_miss) / elapsed_s,
        "http_roundtrip_ms": _percentiles(row.roundtrip_ms for row in successful),
        "arrival_to_response_ms": _percentiles(
            row.roundtrip_ms + row.scheduling_delay_ms for row in successful
        ),
        "client_scheduling_delay_ms": _percentiles(
            row.scheduling_delay_ms for row in samples
        ),
        "server_ms": _percentiles(
            row.server_ms for row in successful if row.server_ms is not None
        ),
        "server_queue_ms": _percentiles(response.queue_ms for response in responses),
        "http_misses": rtt_miss,
        "http_miss_rate": rtt_miss / len(samples),
        "arrival_miss_rate": arrival_miss / len(samples),
        "engine_misses_among_successes": sum(r.trace.actual_miss for r in responses),
        "engine_estimated_misses_among_successes": sum(
            r.trace.estimated_miss for r in responses
        ),
        "max_other_in_flight": max(
            (r.other_in_flight for r in responses), default=None
        ),
        "exits": dict(Counter(r.trace.exit for r in responses)),
        "retrieval_profiles": dict(
            Counter(r.trace.retrieval_profile or "none" for r in responses)
        ),
        "stages": {
            stage: {"calls": len(values), "latency_ms": _percentiles(values)}
            for stage, values in stages.items()
        },
    }


async def _send(
    client: httpx.AsyncClient, payload: dict, delay_ms: float
) -> HttpObservation:
    started = perf_counter()
    try:
        reply = await client.post("/recommend", json=payload)
    except httpx.RequestError as exc:
        return HttpObservation(
            0,
            (perf_counter() - started) * 1000,
            delay_ms,
            None,
            None,
            type(exc).__name__,
        )
    elapsed_ms = (perf_counter() - started) * 1000
    elapsed_header = reply.headers.get("x-readams-server-ms")
    server_ms = float(elapsed_header) if elapsed_header is not None else None
    if reply.status_code != 200:
        return HttpObservation(
            reply.status_code,
            elapsed_ms,
            delay_ms,
            server_ms,
            None,
            f"HTTP {reply.status_code}",
        )
    response = RecommendationResponse.model_validate_json(reply.content)
    return HttpObservation(200, elapsed_ms, delay_ms, server_ms, response, None)


async def _measure(
    client: httpx.AsyncClient,
    workload: list[WorkloadQuery],
    arrival: Arrival,
    process: psutil.Process,
    mode: Mode,
    budget: float,
) -> tuple[list[HttpObservation], float, dict[str, float | int]]:
    gate = asyncio.Semaphore(arrival.concurrency)
    peak = process.memory_info().rss
    before = process.cpu_times()
    start = perf_counter()

    async def sample_rss() -> None:
        nonlocal peak
        while True:
            await asyncio.sleep(0.05)
            peak = max(peak, process.memory_info().rss)

    async def request(index: int, query: WorkloadQuery) -> HttpObservation:
        offset = arrival.offset(index)
        planned = None if offset is None else start + offset
        if planned is not None:
            await asyncio.sleep(max(0.0, planned - perf_counter()))
        payload = {**asdict(query), "mode": mode, "budget_ms": budget}
        async with gate:
            delay = (
                0.0 if planned is None else max(0.0, (perf_counter() - planned) * 1000)
            )
            return await _send(client, payload, delay)

    monitor = asyncio.create_task(sample_rss())
    try:
        async with asyncio.TaskGroup() as tasks:
            requests = [
                tasks.create_task(request(i, query)) for i, query in enumerate(workload)
            ]
        results = [task.result() for task in requests]
        duration = perf_counter() - start
        after = process.cpu_times()
        final_rss = process.memory_info().rss
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
    cpu_s = after.user - before.user + after.system - before.system
    return (
        results,
        duration,
        {
            "server_cpu_seconds": cpu_s,
            "server_cpu_percent_one_core": 100 * cpu_s / duration,
            "server_peak_sampled_rss_bytes": max(peak, final_rss),
            "server_final_rss_bytes": final_rss,
        },
    )


async def run_load_benchmark(
    port: int, study_dir: Path, output: Path, config: LoadConfig
) -> None:
    if output.exists():
        raise FileExistsError(f"HTTP load output already exists: {output}")
    if not 1 <= port <= 65_535:
        raise ValueError("Port must be between 1 and 65535")
    workload, expected, source_digest = _workload(study_dir, config)
    url = f"http://127.0.0.1:{port}"
    async with httpx.AsyncClient(base_url=url, timeout=10, trust_env=False) as client:
        health = (await client.get("/health")).raise_for_status()
        server = HealthResponse.model_validate_json(health.content)
    if server.bundle_sha256 != expected:
        raise ValueError(
            "The HTTP server does not match the frozen validation workload"
        )
    process = psutil.Process(server.pid)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".http-load-", dir=output.parent) as temporary:
        stage = Path(temporary) / "benchmark"
        stage.mkdir()
        trace_path = stage / "trace.jsonl"
        scenarios = []
        combinations = list(
            product(
                config.concurrency, config.patterns, config.budgets_ms, config.modes
            )
        )
        order = np.random.default_rng(config.seed).permutation(len(combinations))
        with trace_path.open("w", encoding="utf-8") as trace:
            for index in order:
                concurrency, pattern, budget, mode = combinations[index]
                arrival = Arrival(concurrency, pattern, config.rate_rps)
                limits = httpx.Limits(
                    max_connections=concurrency, max_keepalive_connections=concurrency
                )
                async with httpx.AsyncClient(
                    base_url=url, limits=limits, timeout=10, trust_env=False
                ) as client:
                    warmups = await asyncio.gather(
                        *(
                            _send(
                                client,
                                {**asdict(query), "mode": mode, "budget_ms": budget},
                                0.0,
                            )
                            for query in workload[: min(concurrency, server.slots)]
                        )
                    )
                    if any(not row.ok for row in warmups):
                        raise ValueError(
                            "The server returned an error on an isolated warm-up"
                        )
                    rows, duration, resources = await _measure(
                        client, workload, arrival, process, mode, budget
                    )
                identity = {
                    "concurrency": concurrency,
                    "pattern": pattern,
                    "budget_ms": budget,
                    "mode": mode,
                }
                scenarios.append(
                    {**identity, **summarize(rows, budget, duration), **resources}
                )
                for query, row in zip(workload, rows, strict=True):
                    observation = {
                        "status": row.status,
                        "roundtrip_ms": row.roundtrip_ms,
                        "scheduling_delay_ms": row.scheduling_delay_ms,
                        "server_ms": row.server_ms,
                        "response": row.response.model_dump() if row.response else None,
                        "error": row.error,
                    }
                    trace.write(
                        json.dumps(
                            {**identity, "request": asdict(query), **observation},
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    )
        report = {
            "format_version": 1,
            "protocol": "loopback_http_replay",
            "config": asdict(config),
            "server": server.model_dump(),
            "study_report_sha256": source_digest,
            "trace_sha256": _sha256(trace_path),
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "logical_cpus": psutil.cpu_count(),
                "fastapi": fastapi_version,
                "uvicorn": uvicorn.__version__,
                "httpx": httpx.__version__,
                "psutil": psutil.__version__,
            },
            "scenarios": scenarios,
        }
        (stage / "report.json").write_text(
            json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        stage.rename(output)
