"""Publish a conservative, automatic subset without reading reference answers.

No table with structural issues is published. Each published value must occur in
the uncorrected Docling table with its original precision; percent units must be
explicit in the source header/caption/cell. This checks tokens/units, not semantic
truth of every model-produced row label. No verified comparison scope is created.
"""

import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from evidence_planner.datasets import save_dataset
from evidence_planner.executor import execute
from evidence_planner.ingestion import numeric_candidate
from evidence_planner.models import Observation, Query
from evidence_planner.storage import Store, dumps


def main():
    metadata = json.loads(Path("data/pilot/paper-manifest.json").read_text())["papers"]
    papers = {p["paper_id"]: p for p in metadata}
    reports = json.loads(Path("artifacts/table-linking-pilot.json").read_text())
    entities = defaultdict(list)
    entities["paper"] = [dict(p, id=p["paper_id"]) for p in metadata]
    entities["metric"] = [
        {"id": "success", "name": "Task success rate", "normalized_unit": "percent", "direction": "higher"}
    ]
    entities["comparison_scope"] = []
    benchmark_ids, rows, rejected = set(), [], []
    for report in reports:
        source_path = Path(report["source_document"])
        paper_id, ti = source_path.parent.parent.name, report["table_index"]
        if "error" in report or report["interpretation"]["issues"]:
            rejected.append(
                {"paper_id": paper_id, "table": ti, "reason": report.get("error", "structural_issues")}
            )
            continue
        raw = json.loads(source_path.read_text())
        table = raw["tables"][ti]
        raw_cells = table["data"]["table_cells"]
        explicit_percent = "%" in " ".join(report["caption"]) or any(
            c.get("column_header") and "%" in c["text"] for c in raw_cells
        )
        caption = " ".join(report["caption"])
        known = [
            b
            for b in ("WebArena", "VisualWebArena", "WebVoyager", "MiniWoB++")
            if b.lower() in caption.lower()
        ]
        # VisualWebArena contains WebArena as a substring; retain the longest exact name.
        benchmark = max(known, key=len) if known else f"source-unspecified-{paper_id}-t{ti}"
        if benchmark not in benchmark_ids:
            entities["benchmark"].append(
                {"id": benchmark, "name": benchmark, "identity_status": "source_caption_only"}
            )
            benchmark_ids.add(benchmark)
        group = f"auto-{paper_id}-table-{ti}"
        accepted = 0
        for claim in report["checked_claims"]:
            support = explicit_percent or any(
                numeric_candidate(raw_cells[i]["text"])["explicit_unit"] == "percent"
                for i in claim.get("numeric_source_cells", [])
            )
            if (
                claim["metric"] != "success"
                or claim["raw_unit"] != "percent"
                or not support
                or not claim.get("precision_preserved")
            ):
                rejected.append(
                    {
                        "paper_id": paper_id,
                        "table": ti,
                        "row": claim["row_label"],
                        "reason": "unit_precision_or_metric_not_verified",
                    }
                )
                continue
            value = Decimal(claim["raw_value"])
            if not 0 <= value <= 100:
                rejected.append({"paper_id": paper_id, "table": ti, "reason": "success_percent_out_of_range"})
                continue
            suffix = hashlib.sha256(dumps([claim["row_label"], claim["column_label"]])).hexdigest()[:16]
            cfg = f"{group}-{suffix}"
            evidence = f"{cfg}-evidence"
            entities["method"].append(
                {
                    "id": cfg,
                    "name": claim["row_label"],
                    "identity_status": "source_row_not_cross_table_resolved",
                }
            )
            entities["method_configuration"].append(
                {
                    "id": cfg,
                    "method_id": cfg,
                    "raw_configuration_label": claim["row_label"],
                    "settings_status": "model_read_from_printed_columns",
                }
            )
            entities["evidence"].append(
                {
                    "id": evidence,
                    "paper_id": paper_id,
                    "page": report["page"],
                    "crop": report["source_crop"],
                    "crop_sha256": report["crop_sha256"],
                    "table_index": ti,
                    "raw_row_label": claim["row_label"],
                    "column_label": claim["column_label"],
                    "source_numeric_cells": claim["numeric_source_cells"],
                    "model": report["model"],
                    "source_sha256": papers[paper_id]["sha256"],
                    "review_status": "model_interpreted_not_human_reviewed",
                }
            )
            rows.append(
                Observation(
                    id=f"{cfg}-success",
                    paper_id=paper_id,
                    configuration_id=cfg,
                    reporting_group=group,
                    benchmark_id=benchmark,
                    metric_id="success",
                    value=float(value),
                    raw_value=claim["raw_value"],
                    raw_unit="percent",
                    unit="percent",
                    printed_decimal_places=len(claim["raw_value"].partition(".")[2]),
                    evidence_id=evidence,
                    agent_kind=claim["agent_kind"],
                    origin="source_origin_unresolved",
                    annotation_status="automatic_model_roles_numeric_token_and_unit_checked",
                )
            )
            accepted += 1
        if accepted:
            entities["reporting_group"].append(
                {
                    "id": group,
                    "paper_id": paper_id,
                    "table_index": ti,
                    "coverage": "accepted_automatic_subset_only",
                    "compatibility": "source_local_reporting_not_experimental_equivalence",
                }
            )
    digest = hashlib.sha256(dumps([r.model_dump() for r in rows])).hexdigest()[:16]
    target = Path(f"data/indexes/automatic-pilot-{digest}")
    if not target.exists():
        Store.build(target, rows, dict(entities))
        save_dataset(f"data/generated/automatic-pilot-{digest}.json", rows, dict(entities))
    checks = []
    with Store(target) as store:
        for group in entities["reporting_group"]:
            q = Query(metric_id="success", reporting_group=group["id"], k=5)
            results = [execute(store, q, p) for p in ("P01", "P02", "P03", "P04")]
            assert all(r.ids == results[0].ids for r in results)
            checks.append({"query": q.model_dump(), "ids": results[0].ids})
    report = {
        "index": str(target),
        "observations": len(rows),
        "reporting_groups": len(checks),
        "rejected": rejected,
        "checks": checks,
        "qualification": "Automatic model-role subset with numeric/precision/unit checks. "
        "Exact plan agreement over this subset does not establish full table recall, perfect row labels, resolved conflicts or experimental comparability.",
    }
    Path("artifacts/automatic-pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "index": str(target),
                "observations": len(rows),
                "reporting_groups": len(checks),
                "rejections": len(rejected),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
