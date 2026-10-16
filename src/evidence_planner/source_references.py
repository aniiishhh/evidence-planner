"""Validate scoring-only source annotations without loading extracted observations."""

import hashlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("Reference number must be a decimal scalar")
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("Invalid reference decimal") from error
    if not result.is_finite():
        raise ValueError("Reference decimal must be finite")
    return result


def validate_annotations(tables, charts, audit):
    """Structural/arithmetical checks, not certification of source interpretation."""
    frozen_tables = {(t["paper_id"], t["index"]): t for t in audit["tables"]}
    frozen_charts = {(t["paper_id"], t["index"]): t for t in audit["requested_charts"]}
    seen_tables, seen_charts = set(), set()
    counts = dict(
        frozen_tables=0,
        auxiliary_tables=0,
        numeric_tables=0,
        categorical_tables=0,
        numerical_values=0,
        categorical_cells=0,
        chart_regions=0,
        simple_charts=0,
        chart_values=0,
    )
    for table in tables["tables"]:
        key = (table["paper_id"], table["table_index"])
        if key in seen_tables:
            raise ValueError("Duplicate source table")
        seen_tables.add(key)
        if key in frozen_tables:
            if table["source_crops"] != frozen_tables[key]["regions"]:
                raise ValueError("Frozen table crop binding changed")
            counts["frozen_tables"] += 1
        elif table.get("audit_origin") == "explicit_auxiliary_numeric_table":
            counts["auxiliary_tables"] += 1
        else:
            raise ValueError("Unmarked auxiliary table")
        columns = table["columns"]
        types = {c.get("cell_type", "numerical") for c in columns}
        if not columns or not types <= {"numerical", "categorical"}:
            raise ValueError("Unknown column type")
        counts["numeric_tables"] += "numerical" in types
        counts["categorical_tables"] += "categorical" in types
        seen_rows = set()
        for row in table["rows"]:
            if row["source_row"] in seen_rows:
                raise ValueError("Duplicate source row")
            seen_rows.add(row["source_row"])
            if len(row["printed_values"]) != len(columns):
                raise ValueError("Reference row/column arity differs")
            if len(row["metadata"]) != len(table["metadata_headers"]):
                raise ValueError("Reference metadata arity differs")
            for column, value in zip(columns, row["printed_values"], strict=True):
                if value is None:
                    continue
                if column.get("cell_type", "numerical") == "categorical":
                    if value not in {"YES", "NO"}:
                        raise ValueError("Categorical cell must not become a numerical claim")
                    counts["categorical_cells"] += 1
                else:
                    number(value)
                    counts["numerical_values"] += 1
            uncertainty = row.get("uncertainty")
            if uncertainty and (number(uncertainty["printed_value"]) < 0 or not uncertainty.get("kind")):
                raise ValueError("Invalid separate uncertainty")
    if not set(frozen_tables) <= seen_tables:
        raise ValueError("Frozen selected table is missing")
    for chart in charts["charts"]:
        key = (chart["paper_id"], chart["figure_index"])
        if key in seen_charts or key not in frozen_charts:
            raise ValueError("Duplicate or unselected source chart")
        seen_charts.add(key)
        if chart["source_crops"] != frozen_charts[key]["regions"]:
            raise ValueError("Frozen figure crop binding changed")
        counts["chart_regions"] += 1
        counts["simple_charts"] += chart["simple_numeric_audit"]
        if chart["chart_kind"] == "boxplot" and chart["simple_numeric_audit"]:
            raise ValueError("Boxplot must not count as simple chart")
        points = chart["points"]
        for point in points:
            number(point["y"])
            tolerance = number(point["absolute_tolerance"])
            if tolerance < 0 or (point["approximate"] and tolerance == 0):
                raise ValueError("Approximate point requires positive reading tolerance")
            if not point["approximate"] and (tolerance != 0 or point["value_kind"] != "printed_annotation"):
                raise ValueError("Exact chart values require printed annotations")
            if point.get("x_approximate") and number(point["x_tolerance"]) <= 0:
                raise ValueError("Approximate endpoint requires x tolerance")
            if not point["series"] or not point["panel"]:
                raise ValueError("Chart series/panel is missing")
            counts["chart_values"] += 1
        for derived in chart.get("derived", []):
            operands = [points[i] for i in derived["operands"]]
            values = [number(p["y"]) for p in operands]
            if derived["operation"] == "difference" and len(values) == 2:
                value = values[0] - values[1]
            elif derived["operation"] == "sum":
                value = sum(values, Decimal(0))
            else:
                raise ValueError("Unknown derived chart operation")
            if value != number(derived["value"]):
                raise ValueError("Derived chart arithmetic differs")
            if any(p["approximate"] for p in operands):
                total_tolerance = sum(number(p["absolute_tolerance"]) for p in operands)
                if not derived.get("approximate") or number(derived["absolute_tolerance"]) < total_tolerance:
                    raise ValueError("Derived reading tolerance understates operand tolerances")
    if seen_charts != set(frozen_charts):
        raise ValueError("Frozen selected figure is missing")
    declared = {
        "frozen_tables": tables["annotated_frozen_tables"],
        "auxiliary_tables": tables["auxiliary_numeric_tables"],
        "numeric_tables": tables["numeric_tables"],
        "categorical_tables": tables["categorical_tables"],
        "numerical_values": tables["transcribed_measurements"],
        "categorical_cells": tables["categorical_cells"],
        "chart_regions": charts["selected_charts"],
        "simple_charts": charts["simple_bar_or_line_charts"],
        "chart_values": charts["declared_reference_values"],
    }
    if counts != declared or len(seen_tables) != tables["annotated_tables"]:
        raise ValueError(f"Declared annotation counts differ: {counts}")
    return counts


def verify_source_files(root, tables, charts, audit, sources):
    """Verify original inputs and optional inspection renders; never open the live Store."""
    root = Path(root)
    checked = {}

    def check(path, expected):
        if path in checked:
            if checked[path] != expected:
                raise ValueError("Conflicting source hash bindings")
            return
        if file_sha(root / path) != expected:
            raise ValueError(f"Source hash mismatch: {path}")
        checked[path] = expected

    for doc in (tables, charts):
        check("data/qa/source-qa-v1/audit-regions.json", doc["audit_registry_sha256"])
    for entry in [*tables["tables"], *charts["charts"]]:
        source = sources["papers"][entry["paper_id"]]
        check(source["pdf_path"], source["pdf_sha256"])
        check(source["document"], source["document_sha256"])
        for crop in entry["source_crops"]:
            check(crop["crop"], crop["image_sha256"])
        render = entry.get("high_resolution_inspection")
        if render:
            check(render["pdf_path"], render["pdf_sha256"])
            check(render["render"], render["render_sha256"])
    # Bind questions/task registry too, including unchanged pending-at-freeze status.
    check("data/qa/source-qa-v1/questions.json", audit["question_file_sha256"])
    check("data/qa/source-qa-v1/scoring/tasks.json", audit["task_registry_sha256"])
    return len(checked)


def verify_bundle(root):
    root = Path(root)
    base = root / "data/qa/source-qa-v1"
    tables, charts, audit, sources = [
        json.loads((base / name).read_text())
        for name in (
            "scoring/table-references.json",
            "scoring/chart-references.json",
            "audit-regions.json",
            "sources.json",
        )
    ]
    return {
        "counts": validate_annotations(tables, charts, audit),
        "verified_source_files": verify_source_files(root, tables, charts, audit, sources),
        "table_reference_sha256": file_sha(base / "scoring/table-references.json"),
        "chart_reference_sha256": file_sha(base / "scoring/chart-references.json"),
        "qualification": "Source-bound Codex annotations. Structural, hash and arithmetic validation is not independent human review or extraction/answer accuracy.",
    }
