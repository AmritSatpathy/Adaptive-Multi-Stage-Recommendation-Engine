"""Command-line entry points."""

import argparse
import json
from pathlib import Path

from .data.config import PreparationConfig
from .data.prepare import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="readams", description="Adaptive video recommendation"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Prepare a KuaiRand-Pure data bundle")
    prepare.add_argument(
        "--data-dir", required=True, type=Path, help="Extracted Pure data directory"
    )
    prepare.add_argument(
        "--output-dir", required=True, type=Path, help="New output directory"
    )
    prepare.add_argument(
        "--config", required=True, type=Path, help="Preparation TOML configuration"
    )
    baselines = commands.add_parser(
        "baselines", help="Compare retrieval baselines on validation"
    )
    factors = commands.add_parser(
        "factorization",
        help="Compare implicit ALS and BPR against the retrieval baselines",
    )
    _add_evaluation_options(baselines)
    _add_evaluation_options(factors)
    factors.add_argument(
        "--factors", type=int, default=24, help="Latent dimensions (default: 24)"
    )
    factors.add_argument(
        "--als-iterations", type=int, default=6, help="ALS iterations (default: 6)"
    )
    factors.add_argument(
        "--bpr-epochs", type=int, default=6, help="BPR epochs (default: 6)"
    )
    tower = commands.add_parser(
        "two-tower", help="Train and evaluate a two-tower retriever"
    )
    _add_tower_options(tower)
    _add_ann_commands(commands)
    ranking = commands.add_parser(
        "ranking", help="Fit and evaluate exposure-supported LightGBM rankers"
    )
    _add_ranking_options(ranking)
    reranking = commands.add_parser(
        "reranking",
        help="Sweep diversity and novelty weights on saved ranking validation",
    )
    _add_ranking_inputs(reranking)
    reranking.add_argument("--ranking-run", required=True, type=Path)
    reranking.add_argument("--output", required=True, type=Path, help="New JSON report")
    reranking.add_argument(
        "--ranker", choices=("pointwise", "lambdamart"), default="pointwise"
    )
    reranking.add_argument("--limit", type=int, default=50, help="Ranked prefix limit")
    reranking.add_argument(
        "--relevance-weights", type=float, nargs="+", default=[0.25, 0.5, 0.75, 0.9]
    )
    reranking.add_argument("--novelty-weight", type=float, default=0.2)
    policy = commands.add_parser(
        "policy-benchmark", help="Measure fixed and adaptive policies on validation"
    )
    _add_ranking_inputs(policy)
    policy.add_argument("--hnsw-index", required=True, type=Path)
    policy.add_argument("--ranking-run", required=True, type=Path)
    policy.add_argument("--output-dir", required=True, type=Path)
    policy.add_argument("--samples-per-regime", type=int, default=128)
    policy.add_argument("--calibration-days", type=int, default=2)
    policy.add_argument(
        "--budgets-ms", type=float, nargs="+", default=[2.0, 4.0, 8.0, 16.0, 32.0]
    )
    policy.add_argument("--seed", type=int, default=42)
    study = commands.add_parser(
        "offline-study", help="Select on validation and run the frozen final evaluation"
    )
    _add_ranking_inputs(study)
    study.add_argument("--hnsw-index", required=True, type=Path)
    study.add_argument("--ranking-run", required=True, type=Path)
    study.add_argument("--policy-run", required=True, type=Path)
    study.add_argument("--study-dir", required=True, type=Path)
    study.add_argument("--phase", choices=("validation", "test"), required=True)
    study.add_argument("--seeds", type=int, nargs="+")
    study.add_argument("--budgets-ms", type=float, nargs="+")
    study.add_argument("--samples-per-regime", type=int)
    study.add_argument("--sampled-alternatives", type=int)
    study.add_argument("--bootstrap-draws", type=int)
    serve = commands.add_parser(
        "serve", help="Serve the frozen recommendation cascade on loopback"
    )
    _add_ranking_inputs(serve)
    serve.add_argument("--hnsw-index", required=True, type=Path)
    serve.add_argument("--ranking-run", required=True, type=Path)
    serve.add_argument("--policy-run", required=True, type=Path)
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--slots", type=int, default=2)
    serve.add_argument("--queue-capacity", type=int, default=16)
    load = commands.add_parser(
        "load-benchmark", help="Measure real loopback HTTP recommendation load"
    )
    load.add_argument("--study-dir", required=True, type=Path)
    load.add_argument("--output-dir", required=True, type=Path)
    load.add_argument("--port", type=int, default=8000)
    load.add_argument("--concurrency", type=int, nargs="+")
    load.add_argument("--patterns", choices=("closed", "paced", "burst"), nargs="+")
    load.add_argument("--budgets-ms", type=float, nargs="+")
    load.add_argument(
        "--modes", choices=("fast", "balanced", "quality", "adaptive"), nargs="+"
    )
    load.add_argument("--requests", type=int)
    load.add_argument("--rate-rps", type=float)
    load.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare_dataset(
                args.data_dir, args.output_dir, PreparationConfig.from_toml(args.config)
            )
            print(f"Wrote KuaiRand-Pure bundle to {args.output_dir}")
        elif args.command == "two-tower":
            _run_tower(args)
        elif args.command == "ranking":
            _run_ranking(args)
        elif args.command == "reranking":
            _run_reranking(args)
        elif args.command == "policy-benchmark":
            _run_policy_benchmark(args)
        elif args.command == "offline-study":
            _run_offline_study(args)
        elif args.command == "serve":
            _run_serve(args)
        elif args.command == "load-benchmark":
            _run_http_benchmark(args)
        elif args.command in ("index-build", "index-search", "ann-benchmark"):
            _run_ann(args)
        else:
            _run_evaluation(args)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


def _add_evaluation_options(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--bundle", required=True, type=Path, help="Prepared KuaiRand-Pure bundle"
    )
    command.add_argument("--output", required=True, type=Path, help="New JSON report")
    command.add_argument(
        "--k", type=int, default=10, help="Ranking cutoff (default: 10)"
    )
    command.add_argument(
        "--half-life-days", type=float, default=3.0, help="Decay half-life (default: 3)"
    )
    command.add_argument(
        "--neighbors",
        type=int,
        default=100,
        help="CF neighbors per item (default: 100)",
    )
    command.add_argument(
        "--seed",
        type=int,
        action="append",
        help="Experiment seed, repeatable (default: 42, 123, 2024)",
    )
    command.add_argument(
        "--label-lag-minutes",
        type=int,
        help="Gap between training feedback events and validation (default: 60)",
    )


def _add_tower_options(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--bundle", required=True, type=Path, help="Prepared KuaiRand-Pure bundle"
    )
    command.add_argument(
        "--output-dir", required=True, type=Path, help="New model bundle directory"
    )
    command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    command.add_argument("--pooling", choices=("mean", "none"), default="mean")
    command.add_argument("--similarity", choices=("cosine", "dot"), default="cosine")
    command.add_argument("--loss", choices=("softmax", "bpr"), default="softmax")
    command.add_argument(
        "--sampler", choices=("in-batch", "uniform", "popularity"), default="in-batch"
    )
    integers = {
        "embedding-dim": 32,
        "hidden-dim": 64,
        "history-size": 20,
        "batch-size": 128,
        "epochs": 3,
        "patience": 2,
        "seed": 42,
        "threads": 1,
        "k": 10,
        "label-lag-minutes": 60,
    }
    for flag, default in integers.items():
        command.add_argument(
            f"--{flag}", type=int, default=default, help=f"default: {default}"
        )
    command.add_argument("--temperature", type=float, default=0.1, help="default: 0.1")
    command.add_argument(
        "--learning-rate", type=float, default=0.001, help="default: 0.001"
    )


def _run_tower(args: argparse.Namespace) -> None:
    from dataclasses import fields

    try:
        from .evaluation.two_tower import run_two_tower
        from .retrieval.two_tower import TowerConfig
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise ValueError(
            "Install PyTorch with uv sync --locked --extra torch-cpu or torch-cuda"
        ) from exc

    config = TowerConfig(
        **{field.name: getattr(args, field.name) for field in fields(TowerConfig)}
    )
    run_two_tower(
        args.bundle,
        args.output_dir,
        config,
        k=args.k,
        label_lag_minutes=args.label_lag_minutes,
        device=args.device,
        threads=args.threads,
    )
    print(f"Wrote two-tower bundle to {args.output_dir}")


def _add_ann_commands(commands: argparse._SubParsersAction) -> None:
    build = commands.add_parser(
        "index-build", help="Build a FAISS index from M4 item vectors"
    )
    build.add_argument("--items", required=True, type=Path, help="M4 items.npz")
    build.add_argument(
        "--output-dir", required=True, type=Path, help="New index bundle directory"
    )
    build.add_argument("--algorithm", choices=("flat", "hnsw"), default="flat")
    build.add_argument(
        "--ef-search", type=int, default=64, help="Default HNSW search effort"
    )

    search = commands.add_parser(
        "index-search", help="Search a saved FAISS index using query vectors"
    )
    search.add_argument(
        "--index", required=True, type=Path, help="Saved index bundle directory"
    )
    search.add_argument(
        "--queries", required=True, type=Path, help="Query matrix in NumPy .npy format"
    )
    search.add_argument("--output", required=True, type=Path, help="New result .npz")
    search.add_argument("--k", type=int, default=10)
    search.add_argument(
        "--allowed-ids", type=Path, help="Optional raw-ID array in NumPy .npy format"
    )
    search.add_argument("--ef-search", type=int, help="Per-call HNSW search effort")

    benchmark = commands.add_parser(
        "ann-benchmark", help="Benchmark exact and HNSW search on M4 vectors"
    )
    benchmark.add_argument(
        "--bundle", required=True, type=Path, help="Prepared data used by M4"
    )
    benchmark.add_argument(
        "--tower-run", required=True, type=Path, help="Completed M4 output directory"
    )
    benchmark.add_argument(
        "--output", required=True, type=Path, help="New benchmark JSON"
    )
    benchmark.add_argument(
        "--queries", type=int, default=512, help="Maximum warm user-day queries"
    )
    benchmark.add_argument(
        "--candidate-counts", type=int, nargs="+", default=[10, 100, 300, 1000]
    )
    benchmark.add_argument(
        "--search-efforts", type=int, nargs="+", default=[32, 128, 512]
    )
    benchmark.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
    benchmark.add_argument("--repeats", type=int, default=3)
    benchmark.add_argument("--threads", type=int, default=1)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument(
        "--allowed-fraction",
        type=float,
        default=0.25,
        help="Synthetic allow-list fraction, zero to omit",
    )
    for command in (build, benchmark):
        command.add_argument("--hnsw-m", type=int, default=16)
        command.add_argument("--ef-construction", type=int, default=100)


def _run_ann(args: argparse.Namespace) -> None:
    import numpy as np

    try:
        from .retrieval.faiss_index import FaissIndex, IndexConfig, ItemVectors, _sha256
    except ModuleNotFoundError as exc:
        if exc.name != "faiss":
            raise
        raise ValueError("Install FAISS with uv sync --locked --extra faiss") from exc

    if args.command == "index-build":
        items = ItemVectors.load(args.items)
        index = FaissIndex.build(
            items.item_ids,
            items.embeddings,
            IndexConfig(
                args.algorithm,
                items.similarity,
                args.hnsw_m,
                args.ef_construction,
                args.ef_search,
            ),
            source_sha256=_sha256(args.items),
        )
        index.save(args.output_dir)
        print(f"Wrote FAISS index bundle to {args.output_dir}")
    elif args.command == "index-search":
        if args.output.exists():
            raise FileExistsError(f"Search output already exists: {args.output}")
        index = FaissIndex.load(args.index)
        allowed = (
            np.load(args.allowed_ids, allow_pickle=False) if args.allowed_ids else None
        )
        result = index.search(
            np.load(args.queries, allow_pickle=False),
            args.k,
            allowed_item_ids=allowed,
            ef_search=args.ef_search,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            np.savez(file, item_ids=result.item_ids, scores=result.scores)
        print(f"Wrote FAISS search results to {args.output}")
    else:
        from .evaluation.ann import BenchmarkConfig, run_ann_benchmark

        config = BenchmarkConfig(
            query_count=args.queries,
            candidate_counts=tuple(args.candidate_counts),
            search_efforts=tuple(args.search_efforts),
            batch_sizes=tuple(args.batch_sizes),
            hnsw_m=args.hnsw_m,
            ef_construction=args.ef_construction,
            repeats=args.repeats,
            threads=args.threads,
            seed=args.seed,
            allowed_fraction=args.allowed_fraction,
        )
        try:
            run_ann_benchmark(args.bundle, args.tower_run, args.output, config)
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise ValueError(
                "The benchmark needs PyTorch to replay M4 validation queries"
            ) from exc
        print(f"Wrote FAISS benchmark report to {args.output}")


def _add_ranking_inputs(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--bundle",
        required=True,
        type=Path,
        help="Prepared ranking and validation data",
    )
    command.add_argument(
        "--early-bundle",
        required=True,
        type=Path,
        help="Prepared earlier retriever data",
    )
    command.add_argument(
        "--tower-run", required=True, type=Path, help="Earlier trained two-tower output"
    )
    command.add_argument(
        "--index",
        required=True,
        type=Path,
        help="Flat index for the earlier item export",
    )


def _add_ranking_options(command: argparse.ArgumentParser) -> None:
    _add_ranking_inputs(command)
    command.add_argument(
        "--output-dir", required=True, type=Path, help="New ranking run directory"
    )
    command.add_argument("--candidate-count", type=int, default=1000)
    command.add_argument("--batch-size", type=int, default=128)
    command.add_argument("--k", type=int, nargs="+", default=[3, 10])
    command.add_argument("--label-lag-minutes", type=int, default=60)
    command.add_argument("--rounds", type=int, default=80)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--threads", type=int, default=1)


def _run_ranking(args: argparse.Namespace) -> None:
    try:
        from .evaluation.ranking import RankingConfig, run_ranking
        from .ranking.lightgbm_rankers import RankerConfig
    except ModuleNotFoundError as exc:
        if exc.name not in ("lightgbm", "faiss", "torch"):
            raise
        raise ValueError(
            "Install ranking dependencies with uv sync --locked --extra ranking --extra faiss --extra torch-cpu"
        ) from exc
    run_ranking(
        args.bundle,
        args.early_bundle,
        args.tower_run,
        args.index,
        args.output_dir,
        RankingConfig(
            candidate_count=args.candidate_count,
            batch_size=args.batch_size,
            ks=tuple(args.k),
            label_lag_minutes=args.label_lag_minutes,
        ),
        RankerConfig(rounds=args.rounds, seed=args.seed, threads=args.threads),
    )
    print(f"Wrote ranking models and validation report to {args.output_dir}")


def _run_reranking(args: argparse.Namespace) -> None:
    try:
        from .evaluation.reranking import RerankingConfig, run_reranking
    except ModuleNotFoundError as exc:
        if exc.name not in ("lightgbm", "faiss", "torch"):
            raise
        raise ValueError(
            "Install re-ranking replay dependencies with uv sync --locked --extra ranking --extra faiss --extra torch-cpu"
        ) from exc
    run_reranking(
        args.bundle,
        args.early_bundle,
        args.tower_run,
        args.index,
        args.ranking_run,
        args.output,
        RerankingConfig(
            ranker=args.ranker,
            limit=args.limit,
            relevance_weights=tuple(args.relevance_weights),
            novelty_weight=args.novelty_weight,
        ),
    )
    print(f"Wrote re-ranking validation report to {args.output}")


def _run_policy_benchmark(args: argparse.Namespace) -> None:
    try:
        from .evaluation.policy import PolicyBenchmarkConfig, run_policy_benchmark
    except ModuleNotFoundError as exc:
        if exc.name not in ("lightgbm", "faiss", "torch"):
            raise
        raise ValueError(
            "Install policy replay dependencies with uv sync --locked --extra ranking --extra faiss --extra torch-cpu"
        ) from exc
    run_policy_benchmark(
        args.bundle,
        args.early_bundle,
        args.tower_run,
        args.index,
        args.hnsw_index,
        args.ranking_run,
        args.output_dir,
        PolicyBenchmarkConfig(
            samples_per_regime=args.samples_per_regime,
            calibration_days=args.calibration_days,
            budgets_ms=tuple(args.budgets_ms),
            seed=args.seed,
        ),
    )
    print(f"Wrote policy benchmark report and traces to {args.output_dir}")


def _run_offline_study(args: argparse.Namespace) -> None:
    try:
        from .evaluation.study import (
            StudyConfig,
            StudyInputs,
            test_study,
            validate_study,
        )
    except ModuleNotFoundError as exc:
        if exc.name not in ("lightgbm", "faiss", "torch"):
            raise
        raise ValueError(
            "Install offline study dependencies with uv sync --locked --extra ranking --extra faiss --extra torch-cpu"
        ) from exc
    inputs = StudyInputs(
        args.bundle,
        args.early_bundle,
        args.tower_run,
        args.index,
        args.hnsw_index,
        args.ranking_run,
        args.policy_run,
    )
    settings = {
        field: getattr(args, field)
        for field in (
            "seeds",
            "budgets_ms",
            "samples_per_regime",
            "sampled_alternatives",
            "bootstrap_draws",
        )
        if getattr(args, field) is not None
    }
    if args.phase == "test":
        if settings:
            raise ValueError(
                "The final replay takes all study settings from the frozen validation plan"
            )
        test_study(inputs, args.study_dir)
        print(f"Wrote frozen final report and traces to {args.study_dir / 'final'}")
    else:
        for field in ("seeds", "budgets_ms"):
            if field in settings:
                settings[field] = tuple(settings[field])
        validate_study(inputs, args.study_dir, StudyConfig(**settings))
        print(f"Wrote validation report and frozen plan to {args.study_dir}")


def _run_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn

        from .policy.artifacts import PolicyInputs
        from .serving.api import create_app
    except ModuleNotFoundError as exc:
        if exc.name not in ("uvicorn", "fastapi", "lightgbm", "faiss", "torch"):
            raise
        raise ValueError(
            "Install serving dependencies with uv sync --locked --extra serving --extra ranking --extra faiss --extra torch-cpu"
        ) from exc
    if not 1 <= args.port <= 65_535:
        raise ValueError("Port must be between 1 and 65535")
    inputs = PolicyInputs(
        args.bundle,
        args.early_bundle,
        args.tower_run,
        args.index,
        args.hnsw_index,
        args.ranking_run,
        args.policy_run,
    )
    app = create_app(inputs, slots=args.slots, queue_capacity=args.queue_capacity)
    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1, access_log=False)


def _run_http_benchmark(args: argparse.Namespace) -> None:
    import asyncio

    try:
        import httpx

        from .serving.benchmark import LoadConfig, run_load_benchmark
    except ModuleNotFoundError as exc:
        if exc.name not in ("httpx", "fastapi", "uvicorn", "psutil"):
            raise
        raise ValueError(
            "Install HTTP benchmark dependencies with uv sync --locked --extra serving"
        ) from exc
    settings = {
        field: tuple(getattr(args, field))
        for field in ("concurrency", "patterns", "budgets_ms", "modes")
        if getattr(args, field) is not None
    }
    settings.update(
        {
            field: getattr(args, field)
            for field in ("requests", "rate_rps", "seed")
            if getattr(args, field) is not None
        }
    )
    try:
        asyncio.run(
            run_load_benchmark(
                args.port, args.study_dir, args.output_dir, LoadConfig(**settings)
            )
        )
    except httpx.HTTPError as exc:
        raise ValueError(
            f"HTTP benchmark could not reach a healthy local server: {exc}"
        ) from exc
    print(f"Wrote HTTP load results and traces to {args.output_dir}")


def _run_evaluation(args: argparse.Namespace) -> None:
    from .evaluation.baselines import (
        DEFAULT_LABEL_LAG_MINUTES,
        DEFAULT_SEEDS,
        BaselineConfig,
        evaluate_baselines,
        evaluate_factorization,
    )
    from .retrieval.factorization import ALSConfig, BPRConfig

    if args.output.exists():
        raise FileExistsError(f"Report already exists: {args.output}")
    config = BaselineConfig(
        k=args.k,
        half_life_days=args.half_life_days,
        neighbors=args.neighbors,
        seeds=tuple(args.seed) if args.seed else DEFAULT_SEEDS,
        label_lag_minutes=(
            DEFAULT_LABEL_LAG_MINUTES
            if args.label_lag_minutes is None
            else args.label_lag_minutes
        ),
    )
    if args.command == "factorization":
        report = evaluate_factorization(
            args.bundle,
            config,
            ALSConfig(factors=args.factors, iterations=args.als_iterations),
            BPRConfig(factors=args.factors, epochs=args.bpr_epochs),
        )
    else:
        report = evaluate_baselines(args.bundle, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2, sort_keys=True, allow_nan=False)
        target.write("\n")
    name = "factorization" if args.command == "factorization" else "baseline"
    print(f"Wrote {name} validation report to {args.output}")
