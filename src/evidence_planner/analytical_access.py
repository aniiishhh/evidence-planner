"""Exact bounded RocksDB access paths and deterministic, source-linked arithmetic."""

import base64
import heapq
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from time import perf_counter
from urllib.parse import unquote

from .analytical_contracts import ANALYTICAL_PROTOCOL, AnalyticalQuery, AnalyticalWork, ValueBounds
from .storage import dumps, prefix, score_key, segment

ANALYTICAL_PLANS = ("P01", "P02", "P03", "P04")


def successor(value):
    """Exclusive end of a byte-prefix subtree, including arbitrary ID suffixes."""
    for i in range(len(value) - 1, -1, -1):
        if value[i] < 255:
            return value[:i] + bytes([value[i] + 1])
    return None


def normalized_query(store, query, work=None):
    q = AnalyticalQuery.model_validate(query)
    store.validate(q)
    raw = store.db[prefix("entity", "metric") + segment(q.metric_id)]
    metric = json.loads(raw)
    unit = metric.get("normalized_unit", metric.get("unit"))
    if work is not None:
        work.metadata_reads += 1
        work.bytes_read += len(raw)
    if q.bounds is not None:
        source = q.bounds.unit or unit
        factor = (
            Decimal("1")
            if source == unit
            else {
                ("ratio", "percent"): Decimal("100"),
                ("percent", "ratio"): Decimal("0.01"),
                ("milliseconds", "seconds"): Decimal("0.001"),
                ("seconds", "milliseconds"): Decimal("1000"),
            }.get((source, unit))
        )
        if factor is None:
            raise ValueError("Bound unit does not match this metric's established source scale")
        bounds = q.bounds.model_dump()
        bounds.update(unit=unit)
        for name in ("lower", "upper"):
            if bounds[name] is not None:
                bounds[name] = str(Decimal(bounds[name]) * factor)
        q = AnalyticalQuery.model_validate(dict(q.model_dump(), bounds=ValueBounds.model_validate(bounds)))
    return q, unit


def generation(store, work=None):
    raw = store.db[b"meta/manifest"]
    if work is not None:
        work.metadata_reads += 1
        work.bytes_read += len(raw)
    return json.loads(raw)["sha256"]


def order_key(q, row):
    return (-row["value"] if q.direction == "higher" else row["value"], row["id"])


def encode_cursor(store, q, row, work):
    payload = {
        "generation": generation(store, work),
        "query": q.model_copy(update={"after": None}).fingerprint,
        "value": row["value"],
        "id": row["id"],
    }
    return base64.urlsafe_b64encode(dumps(payload)).decode().rstrip("=")


def cursor_position(store, q, work):
    if q.after is None:
        return None
    try:
        raw = base64.b64decode(q.after + "=" * (-len(q.after) % 4), altchars=b"-_", validate=True)
        payload = json.loads(raw)
        if set(payload) != {"generation", "query", "value", "id"}:
            raise ValueError
        if (
            payload["generation"] != generation(store, work)
            or payload["query"] != q.model_copy(update={"after": None}).fingerprint
        ):
            raise ValueError
        if (
            isinstance(payload["value"], bool)
            or not isinstance(payload["value"], (int, float))
            or not math.isfinite(payload["value"])
            or not isinstance(payload["id"], str)
        ):
            raise ValueError
        row_raw = store.get(payload["id"])
        work.fetches += 1
        work.bytes_read += len(row_raw)
        row = json.loads(row_raw)
        scope_kind, scope = q.scope
        field = "reporting_group" if scope_kind == "reporting" else "comparison_scope"
        if (
            row[field] != scope
            or row["metric_id"] != q.metric_id
            or row["value"] != payload["value"]
            or not q.matches(row)
            or q.bounds
            and not q.bounds.matches(row["value"])
        ):
            raise ValueError
        return row
    except (ValueError, TypeError, KeyError, UnicodeError) as error:
        raise ValueError("Invalid, stale or differently scoped range cursor") from error


def interval_keys(q, index, cursor=None):
    base = prefix(index, *q.scope, q.metric_id, q.scan_direction)
    start, end = base, successor(base)
    if q.bounds:
        near, far = ("upper", "lower") if q.scan_direction == "higher" else ("lower", "upper")
        value = getattr(q.bounds, near)
        if value is not None:
            boundary = base + score_key(float(value), q.scan_direction) + b"/"
            start = boundary if getattr(q.bounds, near + "_inclusive") else successor(boundary)
        value = getattr(q.bounds, far)
        if value is not None:
            boundary = base + score_key(float(value), q.scan_direction) + b"/"
            end = successor(boundary) if getattr(q.bounds, far + "_inclusive") else boundary
    if cursor:
        after = base + score_key(cursor["value"], q.scan_direction) + b"/" + cursor["id"].encode() + b"\0"
        start = max(start, after)
    return base, start, end


def _decimal(fraction):
    with localcontext() as context:
        context.prec = 34
        return str(Decimal(fraction.numerator) / Decimal(fraction.denominator))


class Accumulator:
    def __init__(self, operation):
        self.operation, self.n, self.total = operation, 0, Fraction(0)
        self.extreme = None
        self.witness = None
        self.samples = []

    def add(self, row, work):
        self.n += 1
        if self.operation in ("single", "sum", "mean"):
            self.total += Fraction(Decimal(str(row["value"])))
            work.rational_additions += 1
        if self.operation in ("min", "max"):
            better = self.extreme is None or (
                row["value"] < self.extreme if self.operation == "min" else row["value"] > self.extreme
            )
            if better or row["value"] == self.extreme and row["id"] < self.witness:
                self.extreme, self.witness = row["value"], row["id"]
        self.samples = heapq.nsmallest(5, [*self.samples, row["id"]])

    def result(self, name="population"):
        if self.operation == "single" and self.n != 1:
            raise ValueError(
                f"{name} operand matches {self.n} claims; identify one claim or request an explicit aggregate"
            )
        if self.operation == "count":
            value = Fraction(self.n)
        elif self.operation in ("sum", "single"):
            value = self.total
        elif not self.n:
            value = None
        elif self.operation == "mean":
            value = self.total / self.n
        else:
            value = Fraction(Decimal(str(self.extreme)))
        return value, {
            "count": self.n,
            "aggregate": self.operation,
            "decimal_value": _decimal(value) if value is not None else None,
            "evidence_sample_ids": [self.witness] if self.witness else self.samples,
        }


def execute_analytical(store, query, plan):
    started = perf_counter()
    if plan not in ANALYTICAL_PLANS:
        raise ValueError("Unsupported analytical physical path")
    work = AnalyticalWork()
    q, unit = normalized_query(store, query, work)
    cursor = cursor_position(store, q, work)
    ordered = plan in ("P03", "P04")
    scope_field = "reporting_group" if q.reporting_group is not None else "comparison_scope"
    required_scope = q.reporting_group if q.reporting_group is not None else q.comparison_scope

    def fetch(oid):
        raw = store.get(oid)
        work.fetches += 1
        work.bytes_read += len(raw)
        return json.loads(raw)

    def posting_ids(filters):
        counts = store.stats[store.group(q)]["counts"]
        field = min(filters, key=lambda f: counts[f].get(filters[f], 0)) if filters else None
        work.seeks += 1
        if field:
            for _, raw in store.scan(prefix("posting", *q.scope, q.metric_id, field, filters[field])):
                work.postings += 1
                yield raw.decode()
        else:
            for key, _ in store.scan(store.group_prefix(q)):
                yield unquote(key.rsplit(b"/", 1)[-1].decode())

    def unordered_rows():
        if plan == "P01":
            yield from (fetch(oid) for oid in posting_ids({}))
        elif q.operation == "difference":
            seen = set()
            for operand in (q.left, q.right):
                filters = dict(q.filters)
                for key, value in operand.filters.items():
                    if key in filters and filters[key] != value:
                        break
                    filters[key] = value
                else:
                    ids = [operand.observation_id] if operand.observation_id else posting_ids(filters)
                    for oid in ids:
                        if oid in seen:
                            continue
                        seen.add(oid)
                        try:
                            row = fetch(oid)
                        except KeyError:
                            if operand.observation_id:
                                raise ValueError("A difference operand observation does not exist") from None
                            raise
                        if row[scope_field] == required_scope and row["metric_id"] == q.metric_id:
                            yield row
        else:
            yield from (fetch(oid) for oid in posting_ids(q.filters))

    def ordered_rows():
        base, start, end = interval_keys(q, "cover" if plan == "P04" else "score", cursor)
        if end is not None and start >= end:
            return
        work.seeks += 1
        work.interval_seeks += 1
        iterator = store.db.iter()
        iterator.seek(start)
        while iterator.valid() and iterator.key().startswith(base) and (end is None or iterator.key() < end):
            raw = iterator.value()
            if plan == "P04":
                work.bytes_read += len(raw)
                yield json.loads(raw)
            else:
                yield fetch(raw.decode())
            iterator.next()
        iterator.status()

    matches = []
    aggregate = Accumulator(q.aggregate) if q.operation == "aggregate" else None
    operands = [Accumulator(o.aggregate) for o in (q.left, q.right)] if q.operation == "difference" else None
    candidates = ordered_rows() if ordered else unordered_rows()
    for row in candidates:
        work.scanned += 1
        if not q.matches(row):
            continue
        if not ordered:
            if q.bounds:
                work.value_tests += 1
                if not q.bounds.matches(row["value"]):
                    continue
            if cursor:
                work.cursor_tests += 1
                if order_key(q, row) <= order_key(q, cursor):
                    continue
        if aggregate:
            aggregate.add(row, work)
            if ordered and q.demand:
                break
        elif operands:
            for selector, accumulator in zip((q.left, q.right), operands, strict=True):
                if selector.matches(row):
                    accumulator.add(row, work)
            if all(o.observation_id for o in (q.left, q.right)) and all(a.n for a in operands):
                break
        else:
            matches.append(row)
            if ordered and len(matches) == q.demand:
                break
    result = {
        "protocol": ANALYTICAL_PROTOCOL,
        "plan": plan,
        "variant": "bounded_or_difference",
        "query_hash": q.fingerprint,
        "ids": [],
        "witness_ids": [],
        "value": None,
        "complete": True,
        "coverage_reason": "Exact over the declared stored scope, metadata/value predicates and page or operands; source truth remains separate.",
        "has_more": False,
        "next_cursor": None,
        "query": q.model_dump(),
        "unit": unit,
    }
    if q.operation in ("range", "topk"):
        if not ordered:
            work.sorted_rows = len(matches)
            matches = heapq.nsmallest(q.demand, matches, key=lambda r: order_key(q, r))
        limit = q.page_size if q.operation == "range" else q.k
        result["has_more"] = q.operation == "range" and len(matches) > limit
        result["ids"] = [r["id"] for r in matches[:limit]]
        if result["has_more"]:
            result["next_cursor"] = encode_cursor(store, q, matches[limit - 1], work)
        result["population_complete"] = (
            not result["has_more"] and q.after is None if q.operation == "range" else None
        )
    elif aggregate:
        rational, summary = aggregate.result()
        result.update(aggregate=summary, witness_ids=[aggregate.witness] if aggregate.witness else [])
        if q.aggregate == "count":
            result["unit"] = "claims"
        _assign_number(result, rational)
    else:
        left, ls = operands[0].result("Left")
        right, rs = operands[1].result("Right")
        result.update(
            operands=[ls, rs],
            ids=list(dict.fromkeys(ls["evidence_sample_ids"] + rs["evidence_sample_ids"])),
            difference_mode=q.difference_mode,
        )
        if left is None or right is None:
            result["arithmetic_status"] = "undefined_empty_operand"
        elif q.difference_mode == "relative_percent" and not right:
            result["arithmetic_status"] = "undefined_zero_reference"
        else:
            difference = (left - right) if q.difference_mode == "absolute" else 100 * (left - right) / right
            _assign_number(result, difference)
            result["arithmetic_status"] = "defined"
        result["unit"] = (
            "relative_percent"
            if q.difference_mode == "relative_percent"
            else "claims"
            if q.left.aggregate == "count"
            else "percentage_points"
            if unit == "percent"
            else unit
        )
    result.update(work=work.model_dump(), elapsed_ms=(perf_counter() - started) * 1000)
    return result


def _assign_number(result, rational):
    if rational is None:
        return
    try:
        value = float(rational)
    except OverflowError:
        value = None
    result.update(
        value=value if value is not None and math.isfinite(value) else None,
        decimal_value=_decimal(rational),
        exact_rational={"numerator": str(rational.numerator), "denominator": str(rational.denominator)},
    )
