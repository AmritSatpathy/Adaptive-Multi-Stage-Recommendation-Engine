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
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare_dataset(
                args.data_dir, args.output_dir, PreparationConfig.from_toml(args.config)
            )
            print(f"Wrote KuaiRand-Pure bundle to {args.output_dir}")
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
