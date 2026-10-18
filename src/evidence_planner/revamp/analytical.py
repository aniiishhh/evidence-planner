"""Exact source-column relational operators. SQLite is only a test oracle."""

import re
from collections import defaultdict
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction

OPS = {
    "count",
    "sum",
    "mean",
    "distinct",
    "count_distinct",
    "difference",
    "percentage_point_change",
    "relative_change",
    "ratio",
}
PAIRED = {"difference", "percentage_point_change", "relative_change", "ratio"}


def quantity(number):
    """A rational is authoritative; finite decimals stay exact, others round for display."""
    number = Fraction(number)
    divisor = number.denominator
    for prime in (2, 5):
        while divisor % prime == 0:
            divisor //= prime
    rounded = divisor != 1
    with localcontext() as ctx:
        ctx.prec = max(50, len(str(abs(number.numerator))) + len(str(number.denominator)) + 20)
        value = Decimal(number.numerator) / Decimal(number.denominator)
        if rounded:
            value = value.quantize(Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN)
        display = format(value, "f")
    return {
        "value": display,
        "numerator": str(number.numerator),
        "denominator": str(number.denominator),
        "rounded": rounded,
        "rounding": "half_even_12_decimal_places" if rounded else "exact",
    }


def field(record, name, rd):
    d = record["data"]
    fact = d.get("source_fact")
    if record["kind"] == "configuration":
        if name == "configuration":
            return record["id"]
        if name == "row":
            return d["label"]
        if name == "row_group":
            return None
        config = d
    else:
        config = None
    if name == "value":
        return fact["value"]["raw_decimal"]
    if name == "row":
        return fact["row_label"]["text"]
    if name == "configuration":
        return d["configuration_id"]
    if name == "row_group":
        return fact["group"]["text"] or None
    # A real source-row/configuration join, not properties inherited from the reporting paper.
    config = config or rd.get(d["configuration_id"])["data"]
    if name.startswith("field:"):
        header = name.removeprefix("field:")
        matches = [v["value"] for v in config["fields"] if v["header"].casefold() == header.casefold()]
        return matches[0] if len(matches) == 1 else None
    literal = config["label"] + " " + " ".join(v["value"] for v in config["fields"])
    if name == "backbone":
        matches = list(
            dict.fromkeys(
                re.findall(r"\b(?:gpt|gemini|claude|qwen|llama|deepseek|mistral|phi)[\w.\-]*", literal, re.I)
            )
        )
    elif name == "model_size":
        declared = [
            v["value"]
            for v in config["fields"]
            if re.search(r"\b(size|parameters?|params?)\b", v["header"], re.I)
        ]
        literal = " ".join(declared) if declared else config["label"]
        matches = list(dict.fromkeys(re.findall(r"(?<![\w.])\d+(?:\.\d+)?\s*[BM]\b", literal, re.I)))
    else:
        raise ValueError("Unsupported grouping/distinct field")
    # Literal lexemes only. Ambiguous/missing values remain null, never model guesses.
    return matches[0] if len(matches) == 1 else None


def configurations(q, plan, rd, group):
    ids = (
        rd.posting("kind", "configuration") if plan == "N_SCAN" else rd.posting("parent", group["region_id"])
    )
    rows, identities = [], set()
    for oid in ids:
        if not oid.startswith("configuration:"):
            continue
        r = rd.get(oid)
        label = r["data"]["label"].casefold()
        if (
            group["region_id"] not in r["parent_ids"]
            or not all(s.casefold() in label for s in (q.row_contains, *q.row_filters) if s)
            or any(s.casefold() in label for s in q.exclude_rows)
        ):
            continue
        row = rd.get("row:" + oid.removeprefix("configuration:"))
        cells = row["data"].get("cell_ids", [])
        source_cells = [rd.get(cid)["data"] for cid in cells]
        words = sorted(
            {
                wid
                for cell in source_cells
                for wid in (
                    cell["row_label"]["word_ids"]
                    + (cell["source"]["word_ids"] if cell["role"] == "configuration" else [])
                )
            }
        )
        identity = tuple(sorted(words)) if words else (oid,)
        if identity in identities:
            continue
        identities.add(identity)
        rows.append(r)
    rows.sort(key=lambda r: r["id"])
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(field(r, k, rd) for k in q.group_by)].append(r)
    if not rows and not q.group_by:
        buckets[()] = []
    results = []
    for keys, members in sorted(buckets.items(), key=lambda pair: str(pair[0])):
        vals = [field(r, q.distinct_field, rd) for r in members] if q.operation != "count" else []
        known = sorted({v for v in vals if v is not None})
        results.append(
            {
                "keys": list(keys),
                **quantity(len(members) if q.operation == "count" else len(known)),
                "unit": "count",
                "distinct_values": known if q.operation != "count" else None,
                "contributing_count": len(members),
                "selected_record_count": len(members),
                "null_count": sum(v is None for v in vals),
                "member_ids": [r["id"] for r in members],
            }
        )
    return {
        "operation": q.operation,
        "groups": results,
        "group_by": list(q.group_by),
        "scope": "all source-row configurations in the selected region; no inference of unknown parameter sizes",
    }, rows[:2]


def row_matches(q, record):
    label = record["data"]["source_fact"]["row_label"]["text"].casefold()
    return all(x.casefold() in label for x in (q.row_contains, *q.row_filters) if x) and not any(
        x.casefold() in label for x in q.exclude_rows
    )


def candidates(q, plan, rd, group, bounded):
    """Different physical access paths, one shared semantic selection contract."""
    if plan == "N_ORDER":
        ids = [c["id"] for c in rd.ordered(q.group_id, q.direction, None)]
    elif plan == "N_SCAN":
        ids = rd.posting("kind", "measurement")
    elif plan == "N_POST":
        ids = rd.posting("region_id", group["region_id"])
    else:
        raise ValueError("Unknown analytical access path")
    selected, excluded = [], {"missing": 0, "ineligible": 0, "null_projection": 0}
    if plan == "N_ORDER":
        excluded.update(group.get("excluded_counts", {}))
    for oid in ids:
        r = rd.get(oid)
        d = r["data"]
        if r["kind"] != "measurement" or d.get("group_id") != q.group_id or not row_matches(q, r):
            continue
        if d["value"]["kind"] == "missing":
            excluded["missing"] += 1
            if q.count_mode in {"missing", "all"}:
                selected.append(r)
            continue
        if not d["source_numeric_eligible"]:
            excluded["ineligible"] += 1
            continue
        if q.count_mode == "missing" or not bounded(q, d["value"]["raw_decimal"]):
            continue
        selected.append(r)
    selected.sort(key=lambda r: r["id"])
    return selected, excluded


def execute(q, plan, rd, group, bounded):
    records, excluded = candidates(q, plan, rd, group, bounded)
    if q.operation in PAIRED:
        if len(q.operand_rows) != 2:
            raise ValueError("A paired operation requires target and baseline row selectors")
        operands = []
        for index, selector in enumerate(q.operand_rows):
            selected_records = records
            if getattr(q, "operand_groups", ()):
                gid = q.operand_groups[index]
                if rd.store.stats["numeric_groups"][gid]["unit"] != group["unit"]:
                    raise ValueError("Arithmetic operands must have the same unit")
                subquery = q.model_copy(update={"group_id": gid})
                selected_records, _ = candidates(
                    subquery, plan, rd, rd.store.stats["numeric_groups"][gid], bounded
                )
            matches = [
                r
                for r in selected_records
                if selector.casefold() in r["data"]["source_fact"]["row_label"]["text"].casefold()
            ]
            if len(matches) != 1:
                raise ValueError("Each arithmetic operand must identify exactly one source row")
            operands.append(matches[0])
        a, b = operands
        if a["data"]["source_fact"].get("metric") != b["data"]["source_fact"].get("metric"):
            raise ValueError("Arithmetic operands must describe the same metric")
        if (
            a["id"] == b["id"]
            or not a["data"].get("context_id")
            or a["data"]["context_id"] != b["data"].get("context_id")
        ):
            raise ValueError("Arithmetic requires distinct source values in the same recorded context")
        av, bv = (Fraction(Decimal(r["data"]["value"]["raw_decimal"])) for r in operands)
        if q.operation in {"ratio", "relative_change"} and bv == 0:
            raise ValueError("Cannot divide by a zero baseline")
        if q.operation == "percentage_point_change" and group["unit"] not in {"percent", "ratio"}:
            raise ValueError("Percentage-point subtraction requires percent or established ratio values")
        value = (
            av - bv
            if q.operation in {"difference", "percentage_point_change"}
            else av / bv
            if q.operation == "ratio"
            else (av - bv) / bv * 100
        )
        if q.operation == "percentage_point_change" and group["unit"] == "ratio":
            value *= 100
        unit = (
            "percentage_points"
            if q.operation == "percentage_point_change"
            else "relative_percent"
            if q.operation == "relative_change"
            else "ratio"
            if q.operation == "ratio"
            else group["unit"]
        )
        return {
            "operation": q.operation,
            "groups": [
                {
                    "keys": [],
                    **quantity(value),
                    "unit": unit,
                    "contributing_count": 2,
                    "member_ids": [r["id"] for r in operands],
                }
            ],
            "operand_order": "target_then_baseline",
            "excluded": excluded,
        }, operands
    grouped = defaultdict(list)
    for record in records:
        key = tuple(field(record, name, rd) for name in q.group_by)
        grouped[key].append(record)
    if not q.group_by and not records:
        grouped[()] = []
    output = []
    witnesses = {}
    for key, members in sorted(
        grouped.items(), key=lambda pair: tuple("" if v is None else v for v in pair[0])
    ):
        numbers = [
            Fraction(Decimal(r["data"]["value"]["raw_decimal"]))
            for r in members
            if r["data"]["value"]["kind"] == "printed"
        ]
        item = {
            "keys": list(key),
            "contributing_count": len(numbers),
            "selected_record_count": len(members),
            "member_ids": [r["id"] for r in members],
            "unit": group["unit"],
        }
        if q.operation in {"distinct", "count_distinct"}:
            values = [field(r, q.distinct_field, rd) for r in members]
            item["null_count"] = sum(v is None for v in values)
            values = sorted(set(v for v in values if v is not None))
            # Numeric DISTINCT respects value identity, not printed trailing-zero formatting.
            if q.distinct_field == "value":
                values = [quantity(v)["value"] for v in sorted({Fraction(Decimal(v)) for v in values})]
            item.update(distinct_values=values, **quantity(len(values)), unit="count")
        elif q.operation == "count":
            item.update(**quantity(len(members)), unit="count")
        elif q.operation == "sum":
            item.update(quantity(sum(numbers, Fraction())))
        elif q.operation == "mean":
            item.update(
                quantity(sum(numbers, Fraction()) / len(numbers))
                if numbers
                else {
                    "value": None,
                    "numerator": None,
                    "denominator": None,
                    "rounded": False,
                    "rounding": "undefined_empty_mean",
                }
            )
        elif q.operation in {"min", "max"}:
            item.update(
                quantity((min if q.operation == "min" else max)(numbers)) if numbers else {"value": None}
            )
        else:
            raise ValueError("Unsupported analytical operation")
        output.append(item)
        for r in members[:2]:
            if r["data"]["value"]["kind"] == "printed":
                witnesses[r["id"]] = r
    return {
        "operation": q.operation,
        "group_by": list(q.group_by),
        "groups": output,
        "excluded": excluded,
        "count_mode": q.count_mode,
        "missing_policy": "missing is not zero; unreported markers are counted separately",
        "scope": "descriptive source-column operations; no verified scientific comparison scope",
        "rounding": "exact rational with half-even display only when non-terminating",
    }, list(witnesses.values())
