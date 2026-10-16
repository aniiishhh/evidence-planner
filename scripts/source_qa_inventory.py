"""Bind source audit regions and emit a readable question catalog without answer labels."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from evidence_planner.storage import dumps
from evidence_planner.text_indexing import atomic_json

ROOT = Path("data/qa/source-qa-v1")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, value):
    path = Path(path)
    if path.exists() and dumps(read(path)) != dumps(value):
        raise ValueError("Frozen source region selection changed")
    if not path.exists():
        atomic_json(path, value)


def main():
    questions = read(ROOT / "questions.json")["questions"]
    tasks = read(ROOT / "scoring/tasks.json")["tasks"]
    papers = {p["paper_id"]: p for p in read("data/corpus/manifest.json")["papers"]}
    tables, charts = {}, {}
    for category in ("numerical", "hybrid"):
        for q in questions:
            if tasks[q["id"]]["category"] != category:
                continue
            for region in tasks[q["id"]]["source_regions"]:
                key = (region["paper_id"], region["kind"], region["index"])
                if region["kind"] == "table" and (key in tables or len(tables) < 20):
                    item = tables.setdefault(key, dict(region, question_ids=[], split=q["split"]))
                    item["question_ids"].append(q["id"])
    for q in questions:
        if tasks[q["id"]]["category"] == "chart":
            for region in tasks[q["id"]]["source_regions"]:
                key = (region["paper_id"], region["kind"], region["index"])
                item = charts.setdefault(key, dict(region, question_ids=[], split=q["split"]))
                item["question_ids"].append(q["id"])
    if len(tables) != 20 or len(charts) != 12:
        raise ValueError("Expected 20 audit tables and 12 requested chart regions")
    selection = {
        "question_file_sha256": sha(ROOT / "questions.json"),
        "task_registry_sha256": sha(ROOT / "scoring/tasks.json"),
        "selection": "All 18 numerical-question tables, then first distinct hybrid tables until 20; all 12 chart-question regions. Original regions/captions and unsupported types are retained. No selection using QA outcomes.",
        "tables": list(tables.values()),
        "requested_charts": list(charts.values()),
        "status": "source_regions_bound_numeric_reference_annotations_pending",
        "qualification": "Selected table/column and chart audit regions. Region selection alone is not extraction correctness or numeric annotation. One chart request reads a printed annotation on a box plot; it is not counted as a simple bar/line digitization case.",
    }
    immutable(ROOT / "audit-regions.json", selection)
    immutable("docs/evaluation/source-audit-regions-v1.json", selection)
    for split in ("development", "evaluation"):
        ids = [f"{c['paper_id']}-{c['kind']}-{c['index']}" for c in charts.values() if c["split"] == split]
        immutable(
            ROOT / f"figure-inputs-{split}.json",
            {
                "ids": ids,
                "question_file_sha256": sha(ROOT / "questions.json"),
                "qualification": "Figure classification inputs only; no question text, answers or scoring categories.",
            },
        )
    lines = [
        "# Frozen source-QA questions",
        "",
        "Twenty development and forty evaluation questions, bound to disjoint source papers. This catalog contains requests, not reference answers or measured QA accuracy. Source-aware authoring clarified five chart questions before any QA predictions; the caption-only draft is retained under data/qa/source-qa-drafts/.",
        "",
        "| Category | Development | Evaluation |",
        "| --- | --- | --- |",
    ]
    for category in ("numerical", "semantic", "hybrid", "chart", "unanswerable"):
        counts = Counter(q["split"] for q in questions if tasks[q["id"]]["category"] == category)
        lines.append(f"| {category} | {counts['development']} | {counts['evaluation']} |")
    for split in ("development", "evaluation"):
        lines += ["", f"## {split.title()}", ""]
        for q in questions:
            if q["split"] == split:
                title = "; ".join(
                    f"[{papers[p]['title']}]({papers[p]['abstract_url']})" for p in q["paper_ids"]
                )
                lines += [
                    f"**{q['id']} · {tasks[q['id']]['category']}**",
                    "",
                    q["question"],
                    "",
                    f"Source: {title}.",
                    "",
                ]
    Path("docs/evaluation/source-qa-questions-v1.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "tables": len(tables),
                "chart_regions": len(charts),
                "references": "pending",
                "question_counts": dict(Counter(q["split"] for q in questions)),
            }
        )
    )


if __name__ == "__main__":
    main()
