"""Draw the report's scaling figure from the saved controlled-workload results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt

REPORT_DIR = Path(__file__).resolve().parent
RESULTS = REPORT_DIR.parent / "docs/results/planner-evaluation-v1.json"
SIZES = (1_000, 10_000, 25_000, 50_000)


def main():
    strata = json.loads(RESULTS.read_text())["strata"]
    speedups = {
        (row["family"], row["size"]): row["best_fixed_over_planner"]
        for row in strata
        if row["track"] == "controlled"
    }

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.42, 1.55), layout="constrained")
    for family, marker, color in [
        ("Numerical", "o", "#244f68"),
        ("Hybrid", "s", "#232323"),
    ]:
        ax.plot(
            SIZES,
            [speedups[family.lower(), size] for size in SIZES],
            label=family,
            marker=marker,
            markerfacecolor="white" if marker == "s" else color,
            markersize=4,
            linewidth=1.2,
            color=color,
        )

    ax.axhline(1, color="#666666", linestyle="--", linewidth=0.8, zorder=0)
    ax.set(
        xscale="log",
        xticks=SIZES,
        xticklabels=[f"{size // 1_000}K" for size in SIZES],
        xlabel="Stored observations (log scale)",
        ylabel="Speedup",
        xlim=(800, 61_000),
        ylim=(0, 4),
        yticks=range(5),
        yticklabels=[f"{value}×" for value in range(5)],
    )
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    fig.savefig(REPORT_DIR / "planner-scaling.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
