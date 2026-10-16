"""Render measured planner figures; run in an isolated pinned Matplotlib runtime.

uv run --no-project --python 3.12 --with matplotlib==3.10.7 python scripts/plot_evaluation.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("artifacts/evaluation/v1")
OUT = Path("docs/results/figures")


def read(path):
    return json.loads(Path(path).read_text())


def save(fig, name):
    for suffix in ["svg", "png", "pdf"]:
        fig.savefig(OUT / f"{name}.{suffix}", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reports = [read(p) for p in sorted((ROOT / "evaluation").glob("*.json"))]
    if len(reports) != 8 or any(r["status"] != "complete" for r in reports):
        raise ValueError("Every evaluation stratum must complete before plotting")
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
    colors = {"planner": "#1a567a", "fixed": "#a15d12", "rule": "#627548", "oracle": "#333333"}
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), layout="constrained")
    for row, track in enumerate(["controlled", "source_shaped"]):
        subset = sorted([r for r in reports if r["track"] == track], key=lambda r: r["size"])
        for col, family in enumerate(["numerical", "hybrid"]):
            ax = axes[row, col]
            x = [r["size"] for r in subset]
            for key, label, style in [
                ("planner", "Cost planner", "-o"),
                ("fixed", "Best fixed in stratum", "-s"),
                ("rule", "Selectivity rule", "-^"),
                ("oracle", "Hindsight execution + evidence", "--."),
            ]:
                y = []
                for r in subset:
                    s = r["summary"][family]
                    total = (
                        s["planner_total_ms"]
                        if key == "planner"
                        else min(s["fixed_with_hydration_totals_ms"].values())
                        if key == "fixed"
                        else s["rule_total_ms"]
                        if key == "rule"
                        else s["oracle_with_hydration_ms"]
                    )
                    y.append(total / s["queries"])
                ax.plot(x, y, style, color=colors[key], label=label, linewidth=1.6, markersize=4)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(x, ["1K", "10K", "25K", "50K"])
            ax.set_title(f"{track.replace('_', ' ').title()} · {family}")
            ax.set_xlabel("Stored observations")
            ax.set_ylabel("Mean of per-query medians (ms)")
            ax.grid(axis="y", alpha=0.18)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(
        "Held-out templates and seeds · five warm repetitions\nPlanner and rule include planning and evidence reads",
        fontsize=12,
    )
    save(fig, "planner-scaling-v1")

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6), layout="constrained")
    for row, track in enumerate(["controlled", "source_shaped"]):
        for col, family in enumerate(["numerical", "hybrid"]):
            ax = axes[row, col]
            estimated = []
            observed = []
            zero_estimates = 0
            for r in reports:
                if r["track"] != track:
                    continue
                for case in r["results"]:
                    if case["family"] != family:
                        continue
                    for candidate in case["explain"]["candidates"]:
                        key = candidate["plan"] + (":" + candidate["join"] if family == "hybrid" else "")
                        if candidate["estimated_ms"] > 0 and case["median_ms"][key] > 0:
                            estimated.append(candidate["estimated_ms"])
                            observed.append(case["median_ms"][key])
                        else:
                            zero_estimates += 1
            ax.scatter(estimated, observed, s=7, color=colors["planner"], alpha=0.25, rasterized=True)
            low = min(estimated + observed) * 0.7
            high = max(estimated + observed) * 1.4
            ax.plot([low, high], [low, high], color="#444444", linestyle="--", linewidth=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
            ax.set_title(f"{track.replace('_', ' ').title()} · {family}")
            ax.set_xlabel("Estimated access-path time (ms)")
            ax.set_ylabel("Observed median access-path time (ms)")
            if zero_estimates:
                ax.text(
                    0.02,
                    0.98,
                    f"{zero_estimates} zero estimates retained in JSON",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=8,
                )
    fig.suptitle(
        "Cost predictions include poor estimates · positive values on log axes\nZero estimates remain in JSON; evidence hydration is separate",
        fontsize=12,
    )
    save(fig, "planner-prediction-v1")

    fig, ax = plt.subplots(figsize=(8.4, 5), layout="constrained")
    for track, color in [("controlled", colors["planner"]), ("source_shaped", colors["fixed"])]:
        for family, style in [("numerical", "-"), ("hybrid", "--")]:
            regret = sorted(
                c["median_ms"][c["selected"]] / min(c["median_ms"].values())
                for r in reports
                if r["track"] == track
                for c in r["results"]
                if c["family"] == family
            )
            ax.step(
                regret,
                [(i + 1) / len(regret) for i in range(len(regret))],
                where="post",
                color=color,
                linestyle=style,
                label=f"{track.replace('_', ' ')} · {family}",
            )
    ax.axvline(1.1, color="#777777", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Execution regret: chosen / fastest observed median")
    ax.set_ylabel("Fraction of frozen requests")
    ax.set_ylim(0, 1.03)
    ax.set_title("Failures and timing-scale misses remain in the distribution")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.18)
    save(fig, "planner-regret-v1")
    (OUT / "plot-runtime.json").write_text(
        json.dumps(
            {
                "matplotlib": matplotlib.__version__,
                "method": "Standard Matplotlib, isolated runtime; benchmark environment unchanged.",
                "uncertainty": "Figures use per-query medians over five repetitions; no confidence intervals or independent-workload trial claims.",
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "figures": ["planner-scaling-v1", "planner-prediction-v1", "planner-regret-v1"],
                "formats": ["svg", "png", "pdf"],
            }
        )
    )


if __name__ == "__main__":
    main()
