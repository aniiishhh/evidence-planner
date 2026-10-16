"""Offline generation-bound value boundaries for legacy rank-block statistics.

The sidecar is built before serving, never by a query or inside the planner timer.
Uniform interpolation inside nonconstant bins estimates cost only, not membership.
"""

import hashlib
import json
import math
from time import perf_counter
from urllib.parse import unquote

from .analytical_access import generation
from .models import Query
from .storage import dumps, prefix

STATISTICS_PROTOCOL = "value-boundaries-v1"


def build_statistics(store):
    start = perf_counter()
    groups = {}
    for key, old in store.stats.items():
        kind, scope, metric = [unquote(p) for p in key.rstrip("/").split("/")]
        bins, index, current, n, distinct = [], 0, {}, 0, set()
        for _, raw in store.scan(prefix("cover", kind, scope, metric, "higher")):
            value = json.loads(raw)["value"]
            current.setdefault("maximum", value)
            current["maximum_count"] = current.get("maximum_count", 0) + int(value == current["maximum"])
            current["minimum_count"] = (
                current.get("minimum_count", 0) + 1 if current.get("minimum") == value else 1
            )
            current["minimum"] = value
            distinct.add(value)
            n += 1
            if n == old["rank_bins"][index]["n"]:
                bins.append(dict(current, n=n, distinct=len(distinct)))
                index, n, current, distinct = index + 1, 0, {}, set()
        if current or len(bins) != len(old["rank_bins"]):
            raise ValueError("Statistics and covering-index population disagree")
        groups[key] = bins
    return {
        "protocol": STATISTICS_PROTOCOL,
        "generation": generation(store),
        "legacy_statistics_sha256": hashlib.sha256(dumps(store.stats)).hexdigest(),
        "groups": groups,
        "build_ms": (perf_counter() - start) * 1000,
    }


def validate_statistics(store, statistics):
    if (
        statistics["protocol"] != STATISTICS_PROTOCOL
        or statistics["generation"] != generation(store)
        or statistics["legacy_statistics_sha256"] != hashlib.sha256(dumps(store.stats)).hexdigest()
        or set(statistics["groups"]) != set(store.stats)
    ):
        raise ValueError("Analytical statistics belong to another generation or statistics layout")
    for key, bins in statistics["groups"].items():
        if len(bins) != len(store.stats[key]["rank_bins"]):
            raise ValueError("Analytical rank-block directory is incomplete")
        previous = float("inf")
        for b in bins:
            if not all(isinstance(b.get(k), (float, int)) for k in ("minimum", "maximum")):
                raise ValueError("Invalid value-boundary statistics")
            if not (
                math.isfinite(b["minimum"])
                and math.isfinite(b["maximum"])
                and b["minimum"] <= b["maximum"] <= previous
            ):
                raise ValueError("Invalid value-boundary ordering")
            previous = b["minimum"]
    return statistics


def fraction_in_interval(boundary, bounds, cursor=None, direction="higher"):
    lo, hi = boundary["minimum"], boundary["maximum"]
    lower = float(bounds.lower) if bounds and bounds.lower is not None else float("-inf")
    upper = float(bounds.upper) if bounds and bounds.upper is not None else float("inf")
    if cursor:
        if direction == "higher":
            upper = min(upper, cursor["value"])
        else:
            lower = max(lower, cursor["value"])
    if lo == hi:
        if lo < lower or lo > upper or bounds and not bounds.matches(lo):
            return 0.0
        # Tie IDs are intentionally not materialized in statistics; a cursor at a
        # point mass conservatively charges the remaining block in full.
        return 1.0
    if bounds and (
        (hi == lower and not bounds.lower_inclusive) or (lo == upper and not bounds.upper_inclusive)
    ):
        return 0.0
    if hi < lower or lo > upper or lower > upper:
        return 0.0

    def accepted(value):
        return lower <= value <= upper and (bounds is None or bounds.matches(value))

    edge_count = boundary["minimum_count"] * accepted(lo) + boundary["maximum_count"] * accepted(hi)
    inside = boundary["n"] - boundary["minimum_count"] - boundary["maximum_count"]
    width = max(0.0, min(hi, upper) - max(lo, lower)) / (hi - lo)
    if lower == upper and lo < lower < hi and accepted(lower):
        width = 1 / max(1, boundary["distinct"] - 2)
    return (edge_count + inside * width) / boundary["n"]


def estimate_population(store, q, statistics, cursor=None):
    old = store.stats[store.group(q)]
    pairs = list(zip(old["rank_bins"], statistics["groups"][store.group(q)], strict=True))
    if q.scan_direction == "lower":
        pairs.reverse()
    interval_n = eligible = scanned = 0.0
    remaining = float(q.demand) if q.demand is not None else float("inf")
    for b, boundary in pairs:
        part = b["n"] * fraction_in_interval(boundary, q.bounds, cursor, q.scan_direction)
        p = 1.0 if q.include_conflicts else b["valid"] / b["n"]
        for field, value in q.filters.items():
            p *= b["counts"][field].get(value, 0) / b["n"]
        interval_n += part
        eligible += part * p
        if remaining > 0:
            scanned += min(part, remaining / p) if p else part
            remaining -= part * p
    return {"scope": old["n"], "interval": interval_n, "eligible": eligible, "ordered_scan": scanned}


def posting_size(store, q, filters):
    counts = store.stats[store.group(q)]["counts"]
    return min((counts[f].get(v, 0) for f, v in filters.items()), default=store.stats[store.group(q)]["n"])


def make_query(key):
    kind, scope, metric = [unquote(p) for p in key.rstrip("/").split("/")]
    return Query(
        metric_id=metric, **{"reporting_group" if kind == "reporting" else "comparison_scope": scope}
    )
