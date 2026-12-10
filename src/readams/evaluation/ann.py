"""Matched exact and HNSW benchmarks using the M4 validation query vectors."""

import json
import os
import platform
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import faiss
import numpy as np

from readams.retrieval.baselines import ItemIds
from readams.retrieval.faiss_index import FaissIndex, IndexConfig, ItemVectors, Vectors

from .baselines import _local_day, _sha256


@dataclass(frozen=True)
class BenchmarkConfig:
    query_count: int = 512
    candidate_counts: tuple[int, ...] = (10, 100, 300, 1000)
    search_efforts: tuple[int, ...] = (32, 128, 512)
    batch_sizes: tuple[int, ...] = (1, 32)
    hnsw_m: int = 16
    ef_construction: int = 100
    repeats: int = 3
    threads: int = 1
    seed: int = 42
    allowed_fraction: float = 0.25

    def __post_init__(self) -> None:
        if any(
            type(x) is not int or x <= 0
            for x in (self.query_count, self.repeats, self.threads)
        ):
            raise ValueError(
                "Query count, repeats and threads must be positive integers"
            )
        for values in (self.candidate_counts, self.search_efforts, self.batch_sizes):
            if (
                not values
                or len(set(values)) != len(values)
                or any(type(x) is not int or not 0 < x < 2**31 for x in values)
            ):
                raise ValueError("Sweeps require distinct positive 32-bit integers")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("Benchmark seed must be a nonnegative 64-bit integer")
        if not 0 <= self.allowed_fraction < 1:
            raise ValueError("Allowed fraction must be in [0, 1)")
        IndexConfig(hnsw_m=self.hnsw_m, ef_construction=self.ef_construction)


def _rss_bytes() -> int | None:
    """Return current Linux process RSS when available."""
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, AttributeError, ValueError, IndexError):
        return None


def _recall(expected: ItemIds, retrieved: ItemIds) -> tuple[float, float]:
    counts = [
        len(np.intersect1d(a[a >= 0], b[b >= 0], assume_unique=True))
        for a, b in zip(expected, retrieved, strict=True)
    ]
    return float(np.mean(counts) / expected.shape[1]), float(np.mean(retrieved >= 0))


def _run_case(
    indexes: dict[str, FaissIndex],
    queries: Vectors,
    allowed: ItemIds | None,
    k: int,
    batch_size: int,
    config: BenchmarkConfig,
    rng: np.random.Generator,
) -> list[dict[str, object]]:
    arms = [("flat", None), *(("hnsw", effort) for effort in config.search_efforts)]
    chunks = [
        queries[start : start + batch_size]
        for start in range(0, len(queries), batch_size)
    ]
    samples: list[list[int]] = [[] for _ in arms]
    neighbors: list[list[ItemIds]] = [[] for _ in arms]
    for algorithm, effort in arms:
        for chunk in chunks[:4]:
            indexes[algorithm].search(
                chunk, k, allowed_item_ids=allowed, ef_search=effort
            )
    for repeat in range(config.repeats):
        for i in rng.permutation(len(arms)):
            algorithm, effort = arms[i]
            for chunk in chunks:
                began = perf_counter_ns()
                result = indexes[algorithm].search(
                    chunk, k, allowed_item_ids=allowed, ef_search=effort
                )
                samples[i].append(perf_counter_ns() - began)
                if repeat == 0:
                    neighbors[i].append(result.item_ids)

    truth = np.concatenate(neighbors[0])
    results: list[dict[str, object]] = []
    for (algorithm, effort), durations, ids in zip(
        arms, samples, neighbors, strict=True
    ):
        recall, returned = _recall(truth, np.concatenate(ids))
        p50, p95, p99 = np.quantile(durations, [0.5, 0.95, 0.99]) / 1_000_000
        results.append(
            {
                "algorithm": algorithm,
                "ef_search": effort,
                "k": k,
                "batch_size": batch_size,
                "effective_k": truth.shape[1],
                "recall_at_k": recall,
                "returned_fraction": returned,
                "batches_timed": len(durations),
                "batch_p50_ms": float(p50),
                "batch_p95_ms": float(p95),
                "batch_p99_ms": float(p99),
                "queries_per_second": config.repeats
                * len(queries)
                * 1_000_000_000
                / sum(durations),
            }
        )
    return results


def benchmark_vectors(
    items: ItemVectors,
    queries: Vectors,
    config: BenchmarkConfig,
    source_sha256: str,
) -> dict[str, object]:
    """Measure search calls on shared vectors and filters with a fixed thread budget."""
    if not len(queries) or not len(items.item_ids):
        raise ValueError("A benchmark needs at least one query and one item")
    selection_seed, order_seed = np.random.SeedSequence(config.seed).spawn(2)
    selection = np.random.default_rng(selection_seed)
    order = np.random.default_rng(order_seed)
    profiles: dict[str, ItemIds | None] = {"full": None}
    if config.allowed_fraction:
        size = max(1, int(len(items.item_ids) * config.allowed_fraction))
        profiles["allow_list"] = np.sort(
            selection.choice(items.item_ids, size, replace=False)
        )
    previous_threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(config.threads)
    try:
        indexes: dict[str, FaissIndex] = {}
        builds: dict[str, dict[str, int | float | None]] = {}
        for algorithm in ("flat", "hnsw"):
            settings = IndexConfig(
                algorithm, items.similarity, config.hnsw_m, config.ef_construction
            )
            before = _rss_bytes()
            start = perf_counter_ns()
            index = FaissIndex.build(
                items.item_ids, items.embeddings, settings, source_sha256=source_sha256
            )
            elapsed = perf_counter_ns() - start
            after = _rss_bytes()
            indexes[algorithm] = index
            builds[algorithm] = {
                "build_ms": elapsed / 1_000_000,
                "serialized_bytes_including_ids": index.serialized_bytes,
                "rss_delta_bytes": after - before
                if before is not None and after is not None
                else None,
            }
        cases = []
        for profile, allowed in profiles.items():
            for batch_size in config.batch_sizes:
                for k in config.candidate_counts:
                    for result in _run_case(
                        indexes, queries, allowed, k, batch_size, config, order
                    ):
                        cases.append(
                            {
                                "profile": profile,
                                "eligible_items": len(items.item_ids)
                                if allowed is None
                                else len(allowed),
                                **result,
                            }
                        )
        return {
            "format_version": 1,
            "config": asdict(config),
            "item_count": len(items.item_ids),
            "dimension": indexes["flat"].dimension,
            "similarity": items.similarity,
            "queries": len(queries),
            "embeddings_sha256": source_sha256,
            "builds": builds,
            "results": cases,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "faiss": faiss.__version__,
                "faiss_compile_options": faiss.get_compile_options().strip(),
                "platform": platform.platform(),
            },
        }
    finally:
        faiss.omp_set_num_threads(previous_threads)


def _validation_queries(
    bundle: Path,
    tower_run: Path,
    items: ItemVectors,
    config: BenchmarkConfig,
) -> tuple[Vectors, dict[str, object]]:
    import torch

    from readams.data.schema import CHINA_OFFSET_MS, DAY_MS

    from .tower_replay import load_tower_replay

    checkpoint = tower_run / "best.pt"
    replay = load_tower_replay(bundle, tower_run)
    snapshot = replay.snapshot
    cutoff = snapshot.training.cutoff_ms
    first_seen = snapshot.first_seen.reindex(items.item_ids)
    if not first_seen.lt(cutoff).all():
        raise ValueError(
            "Every indexed item must be eligible before the validation cutoff"
        )
    rows = snapshot.validation["standard"]
    days = (
        rows[["user_id"]]
        .assign(day=_local_day(rows))
        .drop_duplicates()
        .sort_values(["day", "user_id"])
    )
    encoded = replay.data.encode_users(days["user_id"])
    eligible = np.flatnonzero(replay.loaded.trained_users[encoded])
    if not len(eligible):
        raise ValueError("Standard validation contains no warm user-day queries")
    rng = np.random.default_rng(config.seed)
    selection = np.sort(
        rng.choice(eligible, size=min(config.query_count, len(eligible)), replace=False)
    )
    times = np.maximum(
        cutoff,
        days["day"].to_numpy(dtype=np.int64)[selection] * DAY_MS - CHINA_OFFSET_MS,
    )
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(config.threads)
        replay.verify_items(items.item_ids, items.embeddings, items.similarity)
        queries = []
        for start in range(0, len(selection), 128):
            block = slice(start, start + 128)
            queries.append(replay.encode(encoded[selection[block]], times[block]))
    finally:
        torch.set_num_threads(previous_threads)
    selected = np.column_stack((days["user_id"].to_numpy()[selection], times)).astype(
        "<i8"
    )
    return np.concatenate(queries), {
        "protocol": "warm_standard_validation_user_day",
        "standard_user_days": len(days),
        "warm_user_days": len(eligible),
        "query_ids_and_times_sha256": sha256(selected.tobytes()).hexdigest(),
        "checkpoint_sha256": _sha256(checkpoint),
        "validation_start_ms": cutoff,
        "test_start_ms": snapshot.cutoffs_ms["test"],
        "torch_version": str(torch.__version__),
    }


def run_ann_benchmark(
    bundle: Path, tower_run: Path, output: Path, config: BenchmarkConfig
) -> None:
    if output.exists():
        raise FileExistsError(f"Benchmark output already exists: {output}")
    path = tower_run / "items.npz"
    items = ItemVectors.load(path)
    queries, provenance = _validation_queries(bundle, tower_run, items, config)
    report = benchmark_vectors(items, queries, config, _sha256(path))
    report["query_source"] = provenance
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
