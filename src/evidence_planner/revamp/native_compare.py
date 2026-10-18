"""Exact row-identity comparisons; missing and incompatible operands stay unknown."""

import operator
from decimal import Decimal

from evidence_planner.revamp.analytical import quantity
from evidence_planner.revamp.native_catalog import effective_unit

PREDICATES = {"lt": operator.lt, "le": operator.le, "gt": operator.gt,
              "ge": operator.ge, "eq": operator.eq, "ne": operator.ne}
SYMBOLS = {"lt": "<", "le": "≤", "gt": ">", "ge": "≥", "eq": "=", "ne": "≠"}


def compare(api, step, selections, rd):
    if len(selections) != 2 or step.comparison not in PREDICATES:
        raise ValueError("A comparison requires two columns and one supported predicate")
    columns = [api.native.columns[api.native.aliases[s.column]] for s in step.selections]
    if (len({(c["paper_id"], c["region_id"], c["block"]) for c in columns}) != 1
            or any(c["datatype"] != "number" for c in columns)
            or columns[0]["id"] == columns[1]["id"]):
        raise ValueError("Comparison operands must be distinct numerical columns from one source table block")
    maps = [{rid: r for r, rid in side} for side in selections]
    matched, unknown, tested, rows = [], [], [], []
    for rid in sorted(set(maps[0]) | set(maps[1])):
        operands = [m.get(rid) for m in maps]
        reason = None
        if any(r is None for r in operands):
            reason = "operand_not_stored"
        elif any(r["data"]["value"]["kind"] != "printed" for r in operands):
            reason = "missing_operand"
        else:
            units = [effective_unit(r["data"]["source_fact"]) for r in operands]
            if any(u is None or "conflict" in status for u, status in units) or units[0][0] != units[1][0]:
                reason = "unresolved_or_incompatible_units"
        if reason:
            unknown.append({"row_id": rid, "reason": reason,
                            "record_ids": [r["id"] for r in operands if r is not None]})
            continue
        left, right = operands
        tested.extend([left["id"], right["id"]])
        rd.work["decimal_comparisons"] += 1
        if PREDICATES[step.comparison](Decimal(left["data"]["value"]["raw_decimal"]),
                                        Decimal(right["data"]["value"]["raw_decimal"])):
            matched.extend([(left, rid), (right, rid)])
            rows.append({"row_id": rid, "row": api.native.row_data(rid)["label"],
                         "left_id": left["id"], "right_id": right["id"],
                         "left_column": left["data"]["source_fact"]["header"]["text"],
                         "right_column": right["data"]["source_fact"]["header"]["text"],
                         "left": left["data"]["value"]["raw_decimal"],
                         "right": right["data"]["value"]["raw_decimal"],
                         "symbol": SYMBOLS[step.comparison], "unit": units[0][0]})
    region_ids = sorted({api.native.columns[api.native.aliases[s.column]]["region_id"] for s in step.selections})
    sources = [api.source(rd.get(rid), rd) for rid in region_ids]
    population = {"examined_record_ids": sorted({r["id"] for side in selections for r, _ in side}),
                  "examined_row_count": len(set(maps[0]) | set(maps[1])),
                  "compared_row_count": len(tested) // 2, "unknown_rows": unknown,
                  "source_regions": region_ids, "sources": sources,
                  "predicate": {"left": step.selections[0].column, "right": step.selections[1].column,
                                "comparison": step.comparison}}
    group = {**quantity(len(rows)), "unit": "count", "keys": [], "operation": "compare",
             "contributing_count": len(tested) // 2, "member_ids": [r["id"] for r, _ in matched],
             "source": sources[0] if sources else None, "population": population,
             "comparison_rows": rows[:step.limit], "displayed_count": min(step.limit, len(rows)),
             "unknown_count": len(unknown)}
    return {"operation": "compare", "scope": step.label, "groups": [group], "population": population}, matched[:step.limit * 2]
