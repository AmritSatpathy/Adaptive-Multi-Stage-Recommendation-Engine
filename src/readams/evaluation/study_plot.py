"""Export the measured quality–latency frontier for a study phase."""

from pathlib import Path

from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

_STYLES = {
    "fast": ("#287271", "o"),
    "balanced": ("#2b59a2", "s"),
    "quality": ("#6d4c91", "D"),
    "adaptive": ("#bb4d28", "^"),
}


def save_frontier(frontiers: dict, phase: str, path: Path) -> None:
    figure = Figure(figsize=(9.2, 4.0), layout="constrained")
    canvas = FigureCanvasSVG(figure)
    shown = set()
    for axis, (regime, group) in zip(
        figure.subplots(1, 2), frontiers.items(), strict=True
    ):
        for name, point in group["points"].items():
            mode = name.split("/")[1]
            shown.add(mode)
            color, marker = _STYLES[mode]
            axis.scatter(
                point["latency_p95_ms"],
                point["ndcg_at_10"],
                c=color,
                marker=marker,
                s=36,
                zorder=3,
            )
        frontier = [group["points"][name] for name in group["nondominated"]]
        axis.plot(
            [point["latency_p95_ms"] for point in frontier],
            [point["ndcg_at_10"] for point in frontier],
            color="#3e4852",
            linewidth=1.0,
            linestyle="--",
            zorder=2,
        )
        axis.set_title(
            "Standard exposures" if regime == "standard" else "Randomized exposures"
        )
        axis.set_xlabel("Serial p95 latency (ms)")
        axis.set_ylabel("NDCG@10")
        axis.grid(alpha=0.2, zorder=1)
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="none", label=mode.title())
        for mode, (color, marker) in _STYLES.items()
        if mode in shown
    ]
    handles.append(
        Line2D([], [], color="#3e4852", linestyle="--", label="Pareto frontier")
    )
    figure.suptitle(
        f"KuaiRand-Pure {'final test' if phase == 'test' else 'validation'}"
    )
    figure.legend(
        handles=handles, loc="outside lower center", ncols=len(handles), frameon=False
    )
    canvas.print_svg(path, metadata={"Date": None})
