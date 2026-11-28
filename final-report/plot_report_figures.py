"""Generate the report's workflow and answer-quality figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter

REPORT = Path(__file__).resolve().parent
RESULTS = REPORT.parent / "docs/results"
INK = "#142c3a"
ENGINE = "#245873"
BASELINE = "#77777a"


def workflow():
    fig, ax = plt.subplots(figsize=(3.42, 1.53))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.98)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    xs = (0.16, 0.50, 0.84)
    box_width, box_height = 0.27, 0.22
    rows = (
        (0.72, "Once per paper", ("Parse the\nsource PDF", "Extract and\ncheck evidence", "Store and index\nthe evidence")),
        (0.16, "For each question", ("Find sources and\nread the query", "Check scope and\nchoose a route", "Run the plan and\ncite the sources")),
    )
    for y, title, labels in rows:
        ax.text(0.50, y + 0.15, title, ha="center", va="bottom", weight="bold", color=INK)
        for x, label in zip(xs, labels):
            box = FancyBboxPatch(
                (x - box_width / 2, y - box_height / 2), box_width, box_height,
                boxstyle="round,pad=0.01,rounding_size=0.017",
                linewidth=0.8, edgecolor=ENGINE, facecolor="#ecf3f6",
            )
            ax.add_patch(box)
            ax.text(x, y, label, ha="center", va="center", color=INK, fontsize=7.4)
        for left, right in zip(xs, xs[1:]):
            ax.annotate("", (right - 0.145, y), (left + 0.145, y),
                        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8, "shrinkA": 0, "shrinkB": 0})

    ax.plot([xs[2], xs[2], xs[0]], [0.60, 0.45, 0.45], color=ENGINE, lw=0.9)
    ax.annotate("", (xs[0], 0.28), (xs[0], 0.45),
                arrowprops={"arrowstyle": "->", "color": ENGINE, "lw": 0.9, "shrinkA": 0, "shrinkB": 0})
    ax.text(0.50, 0.48, "Reuse records and indexes", va="bottom", ha="center", color=ENGINE, fontsize=7.3)
    fig.savefig(REPORT / "workflow.pdf")
    plt.close(fig)


def answer_quality():
    rows = json.loads((RESULTS / "final-demo-v2.json").read_text())["rows"]
    numerical = [row for row in rows if row["category"] == "numerical"]
    groups = {
        "Direct\ncalculation": [row for row in numerical if row["subcategory"] != "semantic_linked_measurement"],
        "Linked\nmeasurement": [row for row in numerical if row["subcategory"] == "semantic_linked_measurement"],
        "Chart": [row for row in rows if row["category"] == "chart"],
        "Semantic": [row for row in rows if row["category"] == "semantic"],
    }
    positions = range(len(groups))
    fig, ax = plt.subplots(figsize=(3.42, 2.02), layout="constrained")
    for system, label, color, offset in (
        ("engine", "Evidence Planner", ENGINE, -0.22),
        ("text", "Text RAG", BASELINE, 0.22),
    ):
        scores = [(sum(row[system]["grade"] == "complete" for row in group), len(group))
                  for group in groups.values()]
        counts, totals = zip(*scores)
        bars = ax.bar(
            [position + offset for position in positions],
            [count / total for count, total in scores],
            width=0.29, color=color, label=label, zorder=3,
        )
        ax.bar_label(bars, [f"{count}/{total}" for count, total in scores],
                     padding=2.5, fontsize=7, color=INK)

    ax.set(xticks=list(positions), xticklabels=list(groups),
           xlim=(-0.48, len(groups) - 0.52), ylim=(0, 1.14),
           yticks=(0, 0.25, 0.5, 0.75, 1), ylabel="Complete answers")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#e4e7e9", linewidth=0.7, zorder=0)
    ax.tick_params(axis="both", length=0, labelsize=7.1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#d4d9dc")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2,
              frameon=False, fontsize=7.5, handlelength=1.4, columnspacing=1.5)
    fig.savefig(REPORT / "answer-quality.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    workflow()
    answer_quality()
