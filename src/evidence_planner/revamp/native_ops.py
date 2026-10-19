"""Relational selection and exact arithmetic over source identities."""

from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from time import perf_counter

from evidence_planner.revamp import attribute_access
from evidence_planner.revamp.access import Reads
from evidence_planner.revamp.analytical import quantity
from evidence_planner.revamp.native_catalog import effective_unit

PAIRED = {"difference", "percentage_point_change", "relative_change", "ratio"}
AGGREGATE = {"count", "sum", "mean", "distinct", "count_distinct"}


def column_rows(api, step, selection, plan, rd, attribute_cache=None):
    cat = api.native
    gid = cat.aliases[selection.column]
    g = cat.columns[gid]
    chosen = {cat.row_aliases[r] for r in selection.rows}
    predicates = attribute_access.predicates(step, selection)
    ordered = plan == "N_ORDER"
    if ordered:
        # Early stop only without predicates/unions/aggregations, otherwise consume the population.
        bounded_top = (
            len(step.selections) == 1
            and not chosen
            and not step.lower
            and not step.upper
            and not step.group_by
            and step.operation in {"min", "max", "top_k"}
            and not predicates
            and not g['excluded_counts']['ineligible']
        )
        covers = api.native_index.ordered(gid, step.direction, step.limit if bounded_top else None)
        rd.work["ordered_seeks"] += 1
        rd.work["ordered_entries"] += len(covers)
        ids = [
            c["id"]
            for c in covers
            if not chosen or c["row_id"] in chosen
        ]
    elif plan == "N_POST":
        ids = api.native_index.posting(gid)
        rd.work["posting_seeks"] += 1
        rd.work["posting_entries"] += len(ids)
    elif plan == "N_SCAN":
        ids = rd.posting("kind", "measurement" if g["datatype"] == "number" else "cell")
    else:
        raise ValueError("Unknown native access route")
    result = []
    examined = []
    for oid in ids:
        r = rd.get(oid)
        if cat.by_record.get(oid) != gid or oid not in g["record_ids"]:
            continue
        rid = r["data"].get("row_id") or next(p for p in r["parent_ids"] if p.startswith("row:"))
        if not rid.startswith("row:"):
            rid = "row:" + rid
        if chosen and rid not in chosen:
            continue
        if predicates and not all(attribute_access.matches(
            api, predicate, rid, plan, rd, attribute_cache if attribute_cache is not None else {}
        ) for predicate in predicates):
            continue
        if g["datatype"] == "number":
            val = r["data"]["value"]
            missing = val["kind"] == "missing"
            if step.count_mode != "numeric" or not missing:
                examined.append((r, rid))
            if step.count_mode == "missing" and not missing or step.count_mode == "numeric" and missing:
                continue
            if missing and (step.lower or step.upper):
                continue
            if not missing:
                if not api._bounded(step, val["raw_decimal"]):
                    continue
        else:
            examined.append((r, rid))
        result.append((r, rid))
    return result, examined


def exact_group(api, step, pairs):
    numeric = [
        (r, rid) for r, rid in pairs if r["kind"] == "measurement" and r["data"]["value"]["kind"] == "printed"
    ]
    units = {effective_unit(r["data"]["source_fact"])[0] for r, _ in numeric}
    statuses = {effective_unit(r["data"]["source_fact"])[1] for r, _ in numeric}
    if step.operation in {"sum", "mean", *PAIRED} and (
        not numeric or None in units or len(units) != 1 or any("conflict" in s for s in statuses)
        or any(r['data']['source_fact'].get('configuration_issues') for r, _ in numeric)
    ):
        raise ValueError("Arithmetic needs nonempty source values with one established, nonconflicting unit")
    if len(step.selections) > 1 and step.operation not in PAIRED:
        groups = [api.native.columns[api.native.aliases[s.column]] for s in step.selections]
        # Continuations may differ in region, never in metric/header/unit/reporting paper.
        if len({(g["paper_id"], g["header"].casefold(), g["unit"]) for g in groups}) != 1:
            raise ValueError("A union requires matching source headers, units and reporting paper")
    values = [Fraction(Decimal(r["data"]["value"]["raw_decimal"])) for r, _ in numeric]
    out = {
        "keys": [],
        "contributing_count": len(numeric),
        "selected_record_count": len(pairs),
        "member_ids": [r["id"] for r, _ in pairs],
        "unit": next(iter(units)) if len(units) == 1 else None,
    }
    if step.operation in {"distinct", "count_distinct"}:

        def value(r, rid):
            if step.distinct_field == "value":
                return (
                    r["data"]["value"].get("raw_decimal")
                    if r["kind"] == "measurement"
                    else r["data"]["source"]["text"]
                )
            return api.native.field(rid, step.distinct_field)

        projected = [value(r, rid) for r, rid in pairs]
        known = sorted({v for v in projected if v is not None})
        if step.distinct_field == "value" and numeric:
            known = [quantity(v)["value"] for v in sorted({Fraction(Decimal(v)) for v in known})]
        out.update(
            quantity(len(known)),
            distinct_values=known,
            null_count=sum(v is None for v in projected),
            unit="count",
        )
    elif step.operation == "count":
        out.update(quantity(len(pairs)), unit="count")
    elif step.operation == "sum":
        out.update(quantity(sum(values, Fraction())))
    elif step.operation == "mean":
        out.update(quantity(sum(values, Fraction()) / len(values)))
    else:
        raise ValueError("Unsupported native aggregate")
    return out


def execute(api, step, plan):
    started = perf_counter()
    if step.operation in {"min", "max"}:
        step = step.model_copy(
            update={"direction": "lower" if step.operation == "min" else "higher", "limit": 1}
        )
    if step.operation not in {"lookup", *PAIRED}:
        for sel in step.selections:
            g = api.native.columns[api.native.aliases[sel.column]]
            quality = api.native.extraction.get(g["region_id"].removeprefix("region:"), {})
            if quality.get("status") in {"partial", "quarantined"}:
                raise ValueError(
                    "This source table is incompletely extracted; a full-population aggregate or ranking is not reliable yet"
                )
    rd = Reads(api.store)
    attribute_cache = {}
    populations = [column_rows(api, step, s, plan, rd, attribute_cache) for s in step.selections]
    attribute_coverage = attribute_access.coverage(api, step)
    selections = [selected for selected, _ in populations]
    examined = {r['id']: (r, rid) for _, population in populations for r, rid in population}
    pairs = [p for sub in selections for p in sub]
    unique = {r["id"]: (r, rid) for r, rid in pairs}
    pairs = [unique[k] for k in sorted(unique)]
    analysis = None
    if step.operation == "compare":
        from evidence_planner.revamp.native_compare import compare

        analysis, pairs = compare(api, step, selections, rd)
    elif step.operation in PAIRED:
        if any(len(s) != 1 for s in selections):
            raise ValueError("Each arithmetic operand must resolve to exactly one stored value")
        ordered_pairs = [s[0] for s in selections]
        # Reuse nonempty/unit guard. Row identity supplies configuration equality when methods are columns.
        guard_step = step.model_copy(update={"operation": "sum", "selections": step.selections[:1]})
        exact_group(api, guard_step, ordered_pairs)
        facts = [r["data"]["source_fact"] for r, _ in ordered_pairs]
        a, b = (Fraction(Decimal(r["data"]["value"]["raw_decimal"])) for r, _ in ordered_pairs)
        units = [effective_unit(f)[0] for f in facts]
        regions = [r["data"]["region_id"] for r, _ in ordered_pairs]
        selected_groups = [api.native.aliases[s.column] for s in step.selections]
        if selected_groups[0] != selected_groups[1] and ordered_pairs[0][1] != ordered_pairs[1][1]:
            raise ValueError(
                "Paired values must share a native row or metric column; arbitrary cross-dimensional arithmetic is ambiguous"
            )
        if regions[0] != regions[1]:
            raise ValueError("Paired arithmetic currently requires one source table/context")
        if step.operation in {"ratio", "relative_change"} and b == 0:
            raise ValueError("Zero baseline cannot be divided")
        if step.operation == "percentage_point_change" and units[0] not in {"percent", "ratio"}:
            raise ValueError("Percentage points need established percent/ratio values")
        value = (
            a - b
            if step.operation in {"difference", "percentage_point_change"}
            else a / b
            if step.operation == "ratio"
            else (a - b) / b * 100
        )
        if step.operation == "percentage_point_change" and units[0] == "ratio":
            value *= 100
        unit = (
            "percentage_points"
            if step.operation == "percentage_point_change"
            else "relative_percent"
            if step.operation == "relative_change"
            else "ratio"
            if step.operation == "ratio"
            else units[0]
        )
        analysis = {
            "operation": step.operation,
            "groups": [
                {
                    "keys": [],
                    **quantity(value),
                    "unit": unit,
                    "member_ids": [r["id"] for r, _ in ordered_pairs],
                    "contributing_count": 2,
                }
            ],
            "scope": step.label,
            "operand_order": "target_then_baseline",
        }
        pairs = ordered_pairs
    elif step.operation in AGGREGATE or step.group_by:
        buckets = defaultdict(list)
        for r, rid in pairs:
            buckets[tuple(api.native.field(rid, k) for k in step.group_by)].append((r, rid))
        # An empty selection cannot become a reported zero SUM/MEAN.
        if not pairs and step.operation not in {"count", "count_distinct", "distinct"}:
            raise ValueError("No stored rows satisfy the requested population")
        if not pairs and not step.group_by:
            buckets[()] = []
        groups = []
        for key, members in sorted(buckets.items(), key=lambda p: str(p[0])):
            group = exact_group(api, step, members)
            group["keys"] = list(key)
            groups.append(group)
        analysis = {
            "operation": step.operation,
            "groups": groups,
            "group_by": step.group_by,
            "scope": step.label,
            "missing_policy": "Missing is not zero; aggregation is descriptive over selected source records",
        }
        if not pairs:
            # A zero count is a calculation over an actually examined population,
            # never a fabricated printed zero. Keep its lineage separate from members.
            population_ids = sorted(examined)
            source_regions = sorted({
                api.native.columns[api.native.aliases[s.column]]["region_id"] for s in step.selections
            })
            population_sources = [api.source(rd.get(rid), rd) for rid in source_regions]
            provenance = {
                "examined_record_ids": population_ids,
                "examined_record_count": len(population_ids),
                "source_regions": source_regions,
                "sources": population_sources,
                "predicate": {"count_mode": step.count_mode, "lower": step.lower, "upper": step.upper},
            }
            analysis["population"] = provenance
            for group in groups:
                group["population"] = provenance
                group["source"] = population_sources[0] if population_sources else None
        # All membership IDs in trace; bounded source witnesses in the writer packet.
        pairs = [p for members in buckets.values() for p in members[:2]]
    elif step.operation in {"min", "max", "top_k"}:
        if any(r["kind"] != "measurement" or r["data"]["value"]["kind"] != "printed" for r, _ in pairs):
            raise ValueError("Ranking requires printed numerical source values")
        units = {effective_unit(r["data"]["source_fact"])[0] for r, _ in pairs}
        if len(units) > 1 or any('conflict' in effective_unit(r['data']['source_fact'])[1] for r, _ in pairs):
            raise ValueError("Ranking cannot mix source units")
        if any(r['data']['source_fact'].get('configuration_issues') for r, _ in pairs):
            raise ValueError('Ranking requires unambiguous configuration attribution')
        pairs.sort(
            key=lambda p: (
                (-1 if step.direction == "higher" else 1)
                * Fraction(Decimal(p[0]["data"]["value"]["raw_decimal"])),
                p[0]["id"],
            )
        )
        pairs = pairs[: step.limit]
    else:
        pairs = pairs[: step.limit]
    if not pairs and analysis is None:
        raise ValueError("No stored values satisfy the requested source conditions")
    operator_ms = (perf_counter() - started) * 1000
    start = perf_counter()
    measurements, evidence = [], []
    for r, rid in pairs:
        if r["kind"] == "measurement":
            m = api.measurement(r, rd)
            m["unit"], m["unit_status"] = effective_unit(r["data"]["source_fact"])
            m["configuration"] = api.native.row_data(rid)
            measurements.append(m)
        else:
            evidence.append(
                {
                    "id": r["id"],
                    "kind": "cell",
                    "text": f"{r['data']['row_label']['text']}: {r['data']['header']['text']} = {r['data']['source']['text']}",
                    "score": None,
                    "source": api.source(r, rd),
                }
            )
    evidence.extend(attribute_access.source_evidence(api, attribute_coverage, rd))
    materialization_ms = (perf_counter() - start) * 1000
    return {
        "plan": plan,
        "evidence": evidence,
        "measurements": measurements,
        "analytical": analysis,
        "attribute_coverage": attribute_coverage,
        "signature": {
            "evidence": [e["id"] for e in evidence],
            "measurements": [m["id"] for m in measurements],
            "analytical": analysis,
            "attribute_coverage": attribute_coverage,
        },
        "work": dict(rd.work),
        "vector_work": {},
        "operator_ms": operator_ms,
        "materialization_ms": materialization_ms,
        "observed_ms": operator_ms + materialization_ms,
    }
