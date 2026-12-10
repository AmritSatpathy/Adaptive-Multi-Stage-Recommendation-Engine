"""Build the portfolio Markdown and figures from archived aggregate metrics."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from typing import Any

from matplotlib import rc_context
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure

from readams.evaluation.study_plot import save_frontier

_SOURCE = Path(__file__).resolve().parents[1] / "docs" / "portfolio"
_REGIMES = {"standard": "Standard", "random": "Randomized"}
Json = dict[str, Any]


def _only(rows: list[Json], **match: object) -> Json:
    selected = [
        row for row in rows if all(row[key] == value for key, value in match.items())
    ]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one report row matching {match}, found {len(selected)}"
        )
    return selected[0]


def _fields(row: Json, *keys: str) -> Json:
    return {key: row[key] for key in keys}


def extract_evidence(runs: Path, sources: Json) -> Json:
    """Read the eight pinned aggregate reports and retain the displayed metrics."""
    reports = {}
    for name, source in sources.items():
        path = runs / source["path"]
        contents = path.read_bytes()
        if sha256(contents).hexdigest() != source["sha256"]:
            raise ValueError(
                f"Report SHA-256 does not match pinned evidence for {path}"
            )
        reports[name] = json.loads(contents)

    validation, final = reports["offline_validation"], reports["offline_final"]
    plan = final["plan"]
    if (
        validation["phase"] != "validation"
        or final["phase"] != "test"
        or plan["validation_report_sha256"] != sources["offline_validation"]["sha256"]
        or plan["inputs_sha256"] != validation["inputs_sha256"]
        or plan["inputs_sha256"] != final["inputs_sha256"]
    ):
        raise ValueError("The final report does not match its frozen validation plan")

    ranking_hash = sources["ranking"]["sha256"]
    if (
        final["inputs_sha256"]["ranking_report"] != ranking_hash
        or reports["reranking"]["inputs_sha256"]["ranking_report"] != ranking_hash
    ):
        raise ValueError(
            "Ranking, diversity and final-study artifacts are inconsistent"
        )
    bundle_hash = sha256(
        json.dumps(
            final["inputs_sha256"], sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    http_runs = {}
    for kind in ("smoke", "reference", "overload"):
        report = reports[f"http_{kind}"]
        if report["study_report_sha256"] != sources["offline_validation"]["sha256"]:
            raise ValueError("HTTP report does not match the validation workload")
        if (
            report["server"]["catalogue_items"] != final["catalogue_items"]
            or report["server"]["bundle_sha256"] != bundle_hash
        ):
            raise ValueError(
                "HTTP server and offline study use different frozen artifacts"
            )
        http_runs[kind] = {
            "scenarios": len(report["scenarios"]),
            "requests": sum(row["attempted"] for row in report["scenarios"]),
            "successes": sum(row["successful"] for row in report["scenarios"]),
            "rejections": sum(
                row["status_counts"].get("503", 0) for row in report["scenarios"]
            ),
            "misses": sum(row["http_misses"] for row in report["scenarios"]),
        }

    ann = reports["ann"]
    ann_rows = []
    for k, effort in ((10, 32), (1000, 512)):
        for algorithm, budget in (("flat", None), ("hnsw", effort)):
            row = _only(
                ann["results"],
                algorithm=algorithm,
                ef_search=budget,
                k=k,
                profile="full",
                batch_size=32,
            )
            ann_rows.append(
                _fields(
                    row, "algorithm", "ef_search", "k", "batch_p95_ms", "recall_at_k"
                )
            )

    ranking_rows, diversity_rows = [], []
    for regime in _REGIMES:
        report = reports["ranking"]["validation"][regime]
        ranking_rows.append(
            {
                "regime": regime,
                **_fields(
                    report["support"], "mixed_windows", "observed_positive_inclusion"
                ),
                "ndcg": {
                    arm: values["ndcg_at_10"]
                    for arm, values in report["ranking_metrics_mixed_windows"].items()
                },
            }
        )
        arms = reports["reranking"]["validation"][regime]["arms"]
        for arm in ("ranked", "mmr_0.25"):
            diversity_rows.append(
                {
                    "regime": regime,
                    "arm": arm,
                    **_fields(arms[arm]["at_3"], "ndcg", "intra_list_diversity"),
                }
            )

    offline_rows, stage_rows = [], []
    conditions = final["results"]["conditions"]
    if plan["selection"] != [case["selected_fixed"] for case in conditions]:
        raise ValueError("The final budget cases differ from the frozen selection")
    for regime in _REGIMES:
        for case in conditions:
            observed = case["regimes"][regime]
            adaptive = observed["arms"]["adaptive"]["all"]
            fixed = case["selected_fixed"]
            baseline = observed["arms"][fixed]["all"] if fixed is not None else None
            paired = observed["adaptive_minus_selected"]
            offline_rows.append(
                {
                    "regime": regime,
                    "budget_ms": case["budget_ms"],
                    "fixed": fixed,
                    "adaptive_ndcg": adaptive["quality_at_10"]["ndcg"],
                    "adaptive_p95_ms": adaptive["latency_ms"]["p95"],
                    "fixed_ndcg": baseline["quality_at_10"]["ndcg"]
                    if baseline is not None
                    else None,
                    "fixed_p95_ms": baseline["latency_ms"]["p95"]
                    if baseline is not None
                    else None,
                    "quality_delta": paired["all"]["ndcg"]
                    if paired is not None
                    else None,
                }
            )
        for protocol in ("catalogue", "logged_mixed", "sampled_unobserved"):
            arms = final["results"]["diagnostics"][regime][protocol]["arms"]
            stage_rows.append(
                {
                    "regime": regime,
                    "protocol": protocol,
                    "windows": arms["retrieval_only"]["all"]["queries"],
                    "ndcg": {
                        name: arm["all"]["quality_at_10"]["ndcg"]
                        for name, arm in arms.items()
                    },
                }
            )

    reference = reports["http_reference"]
    http_rows = []
    for concurrency in (1, 4, 8):
        for mode in ("fast", "adaptive"):
            case = _only(
                reference["scenarios"],
                concurrency=concurrency,
                pattern="closed",
                budget_ms=16,
                mode=mode,
            )
            http_rows.append(
                _fields(
                    case,
                    "concurrency",
                    "mode",
                    "http_roundtrip_ms",
                    "successful_rps",
                    "http_miss_rate",
                    "server_queue_ms",
                )
            )
    return {
        "format_version": 1,
        "sources": sources,
        "ann_items": ann["item_count"],
        "ann_rows": ann_rows,
        "ranking_items": reports["ranking"]["catalogue_items"],
        "ranking_rows": ranking_rows,
        "diversity_rows": diversity_rows,
        "offline_rows": offline_rows,
        "stage_rows": stage_rows,
        "offline_frontiers": final["results"]["frontiers"],
        "offline_support": {
            regime: _fields(summary, "sampled_windows", "sampled_users")
            for regime, summary in final["results"]["support"].items()
        },
        "offline_seeds": final["config"]["seeds"],
        "http_rows": http_rows,
        "http_runs": http_runs,
        "http_peak_mib": max(
            case["server_peak_sampled_rss_bytes"] / 2**20
            for case in reference["scenarios"]
        ),
    }


def _table(headers: tuple[str, ...], rows: list[tuple]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    return "\n".join(
        [*lines, *("| " + " | ".join(map(str, row)) + " |" for row in rows)]
    )


def _number(value: float | None, places: int) -> str:
    return "—" if value is None else f"{value:.{places}f}"


def _delta(value: Json | None) -> str:
    if value is None:
        return "—"
    effect = f"{value['delta']:+.5f}"
    interval = value["interval_95"]
    return (
        effect
        if interval is None
        else f"{effect} [{interval[0]:+.5f}, {interval[1]:+.5f}]"
    )


def render_report(template: str, evidence: Json) -> str:
    tables = {
        "ann": _table(
            ("k", "Index", "efSearch", "Exact-neighbor recall", "Batch p95 (ms)"),
            [
                (
                    r["k"],
                    r["algorithm"].upper(),
                    r["ef_search"] or "—",
                    f"{r['recall_at_k']:.2%}",
                    f"{r['batch_p95_ms']:.3f}",
                )
                for r in evidence["ann_rows"]
            ],
        ),
        "ranking": _table(
            (
                "Exposure",
                "Mixed windows",
                "Positive inclusion",
                "Retrieval NDCG@10",
                "Pointwise",
                "LambdaMART",
            ),
            [
                (
                    _REGIMES[r["regime"]],
                    f"{r['mixed_windows']:,}",
                    f"{r['observed_positive_inclusion']:.2%}",
                    *(
                        f"{r['ndcg'][arm]:.5f}"
                        for arm in ("retrieval", "pointwise", "lambdamart")
                    ),
                )
                for r in evidence["ranking_rows"]
            ],
        ),
        "diversity": _table(
            ("Exposure", "Arm", "NDCG@3", "Intra-list diversity@3"),
            [
                (
                    _REGIMES[r["regime"]],
                    "Pointwise" if r["arm"] == "ranked" else "MMR at 0.25",
                    f"{r['ndcg']:.5f}",
                    f"{r['intra_list_diversity']:.5f}",
                )
                for r in evidence["diversity_rows"]
            ],
        ),
        "offline": _table(
            (
                "Exposure",
                "Budget (ms)",
                "Fixed",
                "Fixed NDCG@10",
                "Adaptive NDCG@10",
                "Δ NDCG@10 [95% interval]",
                "Fixed p95 (ms)",
                "Adaptive p95 (ms)",
            ),
            [
                (
                    _REGIMES[r["regime"]],
                    f"{r['budget_ms']:g}",
                    r["fixed"].title() if r["fixed"] else "—",
                    _number(r["fixed_ndcg"], 5),
                    f"{r['adaptive_ndcg']:.5f}",
                    _delta(r["quality_delta"]),
                    _number(r["fixed_p95_ms"], 2),
                    f"{r['adaptive_p95_ms']:.2f}",
                )
                for r in evidence["offline_rows"]
            ],
        ),
        "stages": _table(
            (
                "Protocol",
                "Exposure",
                "Windows",
                "Retrieval NDCG@10",
                "Pointwise",
                "MMR",
            ),
            [
                (
                    r["protocol"].replace("_", " ").capitalize(),
                    _REGIMES[r["regime"]],
                    r["windows"],
                    *(
                        f"{r['ndcg'][arm]:.5f}"
                        for arm in ("retrieval_only", "pointwise", "mmr")
                    ),
                )
                for r in evidence["stage_rows"]
            ],
        ),
        "http": _table(
            (
                "Concurrency",
                "Mode",
                "RTT p50 / p95 / p99 (ms)",
                "Queue p95 (ms)",
                "Success req/s",
                "Deadline misses",
            ),
            [
                (
                    r["concurrency"],
                    r["mode"].title(),
                    " / ".join(
                        f"{r['http_roundtrip_ms'][p]:.2f}"
                        for p in ("p50", "p95", "p99")
                    ),
                    f"{r['server_queue_ms']['p95']:.2f}",
                    f"{r['successful_rps']:.1f}",
                    f"{r['http_miss_rate']:.1%}",
                )
                for r in evidence["http_rows"]
            ],
        ),
        "http_counts": _table(
            (
                "Sweep",
                "Scenarios",
                "Requests",
                "HTTP 200",
                "HTTP 503",
                "Deadline misses",
            ),
            [
                (
                    label.title(),
                    *(
                        f"{row[key]:,}"
                        for key in (
                            "scenarios",
                            "requests",
                            "successes",
                            "rejections",
                            "misses",
                        )
                    ),
                )
                for label in ("smoke", "reference", "overload")
                for row in (evidence["http_runs"][label],)
            ],
        ),
    }
    support = evidence["offline_support"]
    return Template(template).substitute(
        **tables,
        ann_items=f"{evidence['ann_items']:,}",
        ranking_items=f"{evidence['ranking_items']:,}",
        offline_standard=f"{support['standard']['sampled_windows']:,}",
        offline_random=f"{support['random']['sampled_windows']:,}",
        offline_seeds=", ".join(map(str, evidence["offline_seeds"])),
        http_requests=f"{sum(row['requests'] for row in evidence['http_runs'].values()):,}",
        http_peak=f"{evidence['http_peak_mib']:.1f}",
    )


def save_http_plot(rows: list[Json], path: Path) -> None:
    figure = Figure(figsize=(8.5, 3.9), layout="constrained")
    latency, deadline = figure.subplots(1, 2)
    for mode, color, marker in (("fast", "#287271", "o"), ("adaptive", "#bb4d28", "^")):
        series = [row for row in rows if row["mode"] == mode]
        x = [row["concurrency"] for row in series]
        latency.plot(
            x,
            [row["http_roundtrip_ms"]["p95"] for row in series],
            color=color,
            marker=marker,
            label=mode.title(),
        )
        deadline.plot(
            x,
            [100 * row["http_miss_rate"] for row in series],
            color=color,
            marker=marker,
            label=mode.title(),
        )
    latency.axhline(
        16, color="#44505d", linestyle="--", linewidth=1, label="16 ms budget"
    )
    latency.set_ylabel("HTTP RTT p95 (ms)")
    deadline.set_ylabel("Deadline misses (%)")
    deadline.set_ylim(-4, 104)
    for axis in (latency, deadline):
        axis.set_xlabel("Client concurrency")
        axis.set_xticks(sorted({row["concurrency"] for row in rows}))
        axis.grid(alpha=0.22)
    latency.legend(loc="upper left", frameon=False)
    figure.suptitle("Loopback HTTP under closed-loop load")
    FigureCanvasSVG(figure).print_svg(path, metadata={"Date": None})


def build(output: Path, runs: Path | None = None) -> None:
    if output.exists():
        raise FileExistsError(f"Portfolio output already exists: {output}")
    manifest = json.loads((_SOURCE / "sources.json").read_text(encoding="utf-8"))
    sources = manifest["reports"]
    evidence = (
        json.loads((_SOURCE / "evidence.json").read_text(encoding="utf-8"))
        if runs is None
        else extract_evidence(runs, sources)
    )
    if evidence.get("format_version") != 1 or evidence.get("sources") != sources:
        raise ValueError("Portfolio evidence does not match the pinned source manifest")
    encoded = (
        json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if sha256(encoded).hexdigest() != manifest["evidence_sha256"]:
        raise ValueError(
            "Portfolio evidence SHA-256 does not match the source manifest"
        )
    document = render_report(
        (_SOURCE / "template.md").read_text(encoding="utf-8"), evidence
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".portfolio-", dir=output.parent) as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        (stage / "REPORT.md").write_text(document, encoding="utf-8")
        (stage / "evidence.json").write_bytes(encoded)
        with rc_context(
            {"svg.hashsalt": "readams-portfolio-v1", "font.family": "DejaVu Sans"}
        ):
            frontiers = {
                regime: evidence["offline_frontiers"][regime] for regime in _REGIMES
            }
            save_frontier(frontiers, "test", stage / "offline-frontier.svg")
            save_http_plot(evidence["http_rows"], stage / "http-load.svg")
        stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="New report directory"
    )
    parser.add_argument(
        "--runs",
        type=Path,
        help="Original experiment directory for evidence verification",
    )
    args = parser.parse_args()
    try:
        build(args.output_dir, args.runs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Wrote portfolio report and figures to {args.output_dir}")


if __name__ == "__main__":
    main()
