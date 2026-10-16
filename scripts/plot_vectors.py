"""Plot the frozen vector study in the same isolated Matplotlib runtime as other figures."""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

ROOT = Path("artifacts/evaluation/vector-v1")
OUT = Path("docs/results/figures")
COLORS = {"P05": "#276b8d", "P06": "#cf8a38", "P07": "#648047", "P08": "#8664a6"}


def read(path):
    return json.loads(Path(path).read_text())


def save(fig, name):
    for extension in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=180)
    plt.close(fig)


def main():
    summary = read(ROOT / "summary.json")
    if summary["status"] != "complete":
        raise ValueError("Study is incomplete")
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
    labels = {
        "corpus": "Real papers",
        "source_shaped_20261": "Mock 20261",
        "source_shaped_20267": "Mock 20267",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
    for ax, contract, title in zip(
        axes,
        ("exact-k5", "approximate_unconstrained-k5"),
        ("Exact searches", "Approximation allowed, no recall target"),
    ):
        tracks = list(summary["tracks"])
        left = [0.0] * len(tracks)
        for family, color in COLORS.items():
            values = []
            for t in tracks:
                s = summary["tracks"][t]["contracts"][contract]["nonempty"]
                count = sum(n for p, n in s["chosen"].items() if p[:3] == family)
                values.append(100 * count / s["requests"])
            bars = ax.barh([labels[t] for t in tracks], values, left=left, color=color, label=family)
            for bar, v in zip(bars, values):
                if v:
                    ax.text(
                        bar.get_x() + v / 2,
                        bar.get_y() + bar.get_height() / 2,
                        f"{family}\n{v:.0f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=9,
                    )
            left = [a + b for a, b in zip(left, values)]
        ax.set_xlim(0, 100)
        ax.set_xlabel("Chosen share · 40 nonempty cases per track")
        ax.set_title(title)
        ax.invert_yaxis()
    fig.suptitle(
        "Routes change with filters and accuracy contracts\nFrozen held-out query text · k=5 · no routing quotas",
        fontsize=13,
    )
    save(fig, "vector-route-distribution-v1")

    reports = [read(ROOT / "evaluation" / f"{t}.json") for t in summary["tracks"]]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.9), layout="constrained")
    markers = {
        "P05": "o",
        "P06": "s",
        "P07-4": "v",
        "P07-32": "^",
        "P08-4": "<",
        "P08-32": ">",
        "P08-all": "D",
    }
    for ax, report in zip(axes, reports):
        rows = [r for r in report["results"] if r["k"] == 5 and r["eligible"]]
        offsets = {
            "P05": (12, -23, "left"),
            "P06": (-6, 10, "right"),
            "P07-4": (5, -15, "left"),
            "P07-32": (6, 12, "left"),
            "P08-4": (5, -15, "left"),
            "P08-32": (-5, -28, "right"),
            "P08-all": (-4, 18, "right"),
        }
        for plan, marker in markers.items():
            x = statistics.mean(
                r["answers"][plan]["elapsed_ms"] + r["answers"][plan]["hydration_ms"] for r in rows
            )
            y = statistics.mean(r["answers"][plan]["quality"]["strict_id_recall"] for r in rows)
            ax.scatter(x, y, color=COLORS[plan[:3]], marker=marker, s=55, label=plan)
            dx, dy, align = offsets[plan]
            ax.annotate(
                plan,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8,
                ha=align,
                arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "#888888"},
            )
        ax.set_xscale("log")
        ax.set_xlim(0.7, 65)
        ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(-0.03, 1.13)
        ax.set_title(labels[report["track"]])
        ax.set_xlabel("Mean search + hydration (ms, log scale)")
        ax.grid(alpha=0.16)
    axes[0].set_ylabel("Mean strict ID recall@5 vs exact vectors")
    fig.suptitle(
        "A faster approximate route can miss many exact neighbors\n40 nonempty cases per track; repeated mock descriptions are not independent relevance labels",
        fontsize=12,
    )
    save(fig, "vector-recall-latency-v1")
    print(json.dumps({"figures": 2, "formats": ["png", "svg", "pdf"]}))


if __name__ == "__main__":
    main()
