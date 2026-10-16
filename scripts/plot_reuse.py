"""Render actual reuse route shares and construction-amortized operator costs."""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("docs/results/figures")
COLORS = {"P02": "#cf8a38", "P04": "#276b8d", "P11": "#648047", "P12": "#8664a6"}


def save(fig, name):
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def percentile(values, p):
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * p)]


def main():
    summary = json.loads(Path("docs/results/reuse-evaluation-v1.json").read_text())
    if summary["status"] != "complete":
        raise ValueError("Study incomplete")
    strata = [s for s in summary["strata"] if s["size"] == 50000]
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.7), layout="constrained")
    states = ["cold", "summary_only", "cache_only", "both"]
    labels = ["No matching entry", "Summary ready", "Query cache ready", "Both ready"]
    for ax, s in zip(axes, strata):
        left = [0.0] * 4
        for plan, color in COLORS.items():
            values = [
                s["states"][state]["chosen"].get(plan, 0) / s["states"][state]["requests"] * 100
                for state in states
            ]
            bars = ax.barh(labels, values, left=left, color=color, label=plan)
            for bar, value in zip(bars, values):
                if value >= 7:
                    ax.text(
                        bar.get_x() + value / 2,
                        bar.get_y() + bar.get_height() / 2,
                        f"{plan}\n{value:.0f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=9,
                    )
            left = [a + b for a, b in zip(left, values)]
        ax.set_title(
            s["track"].replace("_", " ").title() + f" · {s['states']['cold']['requests']} queries per state"
        )
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Chosen share (%)")
    fig.suptitle(
        "Reuse changes the cheapest route, but does not always win\n50K observations · frozen evaluation requests · measured payload costs",
        fontsize=12,
    )
    save(fig, "reuse-route-distribution-v1")

    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.8), layout="constrained")
    horizons = [1, 2, 5, 10, 50]
    for ax, s in zip(axes, strata):
        for plan, state in [("P11", "summary_only"), ("P12", "cache_only")]:
            cases = [c["operator"] for c in s["amortization"] if c["plan"] == plan and c["state"] == state]
            ratios = [
                [
                    c["horizons"][str(h)]["build_plus_hits_ms"] / c["horizons"][str(h)]["fresh_executions_ms"]
                    for c in cases
                ]
                for h in horizons
            ]
            ax.plot(
                horizons,
                [statistics.median(v) for v in ratios],
                "-o",
                color=COLORS[plan],
                label=f"{plan} · median",
                markersize=4,
            )
            ax.fill_between(
                horizons,
                [percentile(v, 0.1) for v in ratios],
                [percentile(v, 0.9) for v in ratios],
                color=COLORS[plan],
                alpha=0.13,
            )
        ax.axhline(1, color="#555555", linestyle="--", linewidth=1, label="Fresh execution")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(horizons, [str(h) for h in horizons])
        ax.set_title(s["track"].replace("_", " ").title())
        ax.set_xlabel("Lookups after paying construction once")
        ax.grid(alpha=0.16)
    axes[0].set_ylabel(
        "(Build + hits) / fresh execution cost\nLower is faster; shaded range = 10th–90th percentile"
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(
        "Construction can outweigh warm reuse savings\nOperator + evidence costs; independent per-query scenarios, not pooled workload totals",
        fontsize=12,
    )
    save(fig, "reuse-amortization-v1")
    print(json.dumps({"figures": 2, "formats": ["png", "svg", "pdf"]}))


if __name__ == "__main__":
    main()
