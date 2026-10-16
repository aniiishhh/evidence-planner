"""Versioned summaries and full-result caches, stored in RocksDB.

Cache keys contain the immutable corpus digest and complete query policy. Summary
keys omit only the requested aggregate, since all five sufficient statistics are
stored together. These operators do not pretend their population cost was free.
"""

import hashlib
import json
import math
from time import perf_counter

from .models import Execution, Work
from .storage import dumps, prefix


def key(store, query, kind):
    corpus = json.loads(store.db[b"meta/manifest"])["sha256"]
    policy = query.model_dump()
    if kind == "summary":
        for field in ("aggregate", "direction", "k"):
            policy.pop(field)
    digest = hashlib.sha256(dumps(policy)).hexdigest()
    return prefix(kind, corpus) + digest.encode()


def available(store, query, plan):
    if plan not in store.reuse_kinds:
        return False
    if plan == "P11":
        return query.operation == "aggregate" and _probe(store, key(store, query, "summary")) is not None
    if plan == "P12":
        return _probe(store, key(store, query, "query-cache")) is not None
    return False


def _probe(store, target):
    probes = getattr(store, "_reuse_probes", None)
    if probes is None:
        return store.db.get(target)
    if target not in probes:
        probes[target] = store.db.get(target)
    return probes[target]


def materialize_rollup(store, query, *, children):
    """Combine complete, disjoint nonnullable agent_kind partitions safely."""
    from .models import Query

    started = perf_counter()
    children = list(children)
    if query.operation != "aggregate" or "agent_kind" in query.filters:
        raise ValueError("Rollup requires an aggregate parent without an agent_kind filter")
    store.validate(query)
    target = key(store, query, "summary")
    if store.db.get(target) is not None:
        raise FileExistsError("Summary already exists for this generation and policy")
    domain = set(store.stats[store.group(query)]["counts"]["agent_kind"])
    partitions, parts, work = [], [], Work()
    for child in children:
        child = Query.model_validate(child.model_dump())
        value = child.filters.get("agent_kind")
        expected = query.model_copy(update={"filters": {**query.filters, "agent_kind": value}})
        if value not in domain or key(store, child, "summary") != key(store, expected, "summary"):
            raise ValueError("Rollup child does not match parent generation/scope/filter policy")
        if value in partitions:
            raise ValueError("Rollup partitions must be disjoint")
        raw = store.db.get(key(store, child, "summary"))
        if raw is None:
            raise ValueError("Rollup requires complete stored child summaries")
        entry = json.loads(raw)
        if not entry["complete_over_generation"]:
            raise ValueError("Incomplete rollup child")
        partitions.append(value)
        parts.append(entry)
        work.fetches += 1
        work.seeks += 1
        work.bytes_read += len(raw)
    if set(partitions) != domain:
        raise ValueError("Rollup partitions do not cover the complete generation domain")
    count = sum(p["statistics"]["count"] for p in parts)
    total = math.fsum(p["statistics"]["sum"] for p in parts)
    extrema = {}
    for operation in ("min", "max"):
        candidates = [
            (
                p["statistics"][operation] * (1 if operation == "min" else -1),
                p["extremum_witnesses"][operation][0],
            )
            for p in parts
            if p["statistics"]["count"]
        ]
        extrema[operation] = min(candidates) if candidates else None
    summary = {
        "statistics": {
            "count": count,
            "sum": total,
            "mean": total / count if count else None,
            "min": extrema["min"][0] if extrema["min"] else None,
            "max": -extrema["max"][0] if extrema["max"] else None,
        },
        "extremum_witnesses": {op: [v[1]] if v else [] for op, v in extrema.items()},
        "population_ms": (perf_counter() - started) * 1000,
        "population_work": work.model_dump(),
        "query_policy": query.model_dump(),
        "complete_over_generation": True,
        "construction": "disjoint_agent_kind_rollup",
        "child_summary_keys": [key(store, c, "summary").decode() for c in children],
    }
    store.db[target] = dumps(summary)
    store.db[b"meta/reuse/P11"] = b"true"
    store.reuse_kinds.add("P11")
    return summary


def materialize(store, query):
    if query.operation != "aggregate":
        raise ValueError("Summary materialization requires an aggregate query")
    store.validate(query)
    target = key(store, query, "summary")
    if store.db.get(target) is not None:
        raise FileExistsError("Summary already exists for this generation and policy")
    start = perf_counter()
    values, work = [], Work(seeks=1)
    extrema = {"min": None, "max": None}
    for _, raw in store.scan(prefix("cover", *query.scope, query.metric_id, "higher")):
        work.scanned += 1
        work.bytes_read += len(raw)
        row = json.loads(raw)
        if query.matches(row):
            values.append(row["value"])
            for operation in ("min", "max"):
                current = extrema[operation]
                candidate = (row["value"] if operation == "min" else -row["value"], row["id"])
                if current is None or candidate < current:
                    extrema[operation] = candidate
    total = math.fsum(values)
    result = {
        "count": len(values),
        "sum": total,
        "mean": total / len(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }
    summary = {
        "statistics": result,
        "extremum_witnesses": {op: [entry[1]] if entry else [] for op, entry in extrema.items()},
        "population_ms": (perf_counter() - start) * 1000,
        "population_work": work.model_dump(),
        "query_policy": query.model_dump(),
        "complete_over_generation": True,
    }
    store.db[target] = dumps(summary)
    store.db[b"meta/reuse/P11"] = b"true"
    store.reuse_kinds.add("P11")
    return summary


def populate_cache(store, query, result):
    # Requiring an explicit result prevents hiding execution/population work.
    if not result.complete or result.plan == "P12" or result.query_hash != query.fingerprint:
        raise ValueError("Only complete freshly executed results may populate a cache")
    store.validate(query)
    target = key(store, query, "query-cache")
    if store.db.get(target) is not None:
        raise FileExistsError("Cache entry already exists for this generation and policy")
    store.db[target] = dumps({"query": query.model_dump(), "result": result.model_dump()})
    store.db[b"meta/reuse/P12"] = b"true"
    store.reuse_kinds.add("P12")


def execute_reuse(store, query, plan):
    start = perf_counter()
    store.validate(query)
    if not available(store, query, plan):
        raise ValueError("Reuse operator requires a complete entry for this exact generation and policy")
    target = key(store, query, "summary" if plan == "P11" else "query-cache")
    raw = store.db[target]
    cached = json.loads(raw)
    work = Work(seeks=1, bytes_read=len(raw))
    if plan == "P11":
        return Execution(
            plan=plan,
            query_hash=query.fingerprint,
            value=cached["statistics"][query.aggregate],
            witness_ids=cached.get("extremum_witnesses", {}).get(query.aggregate, []),
            coverage_reason="Complete materialized summary for this corpus generation and exact query policy.",
            work=work,
            elapsed_ms=(perf_counter() - start) * 1000,
        )
    result = cached["result"]
    return Execution(
        plan=plan,
        query_hash=query.fingerprint,
        ids=result["ids"],
        witness_ids=result.get("witness_ids", []),
        value=result["value"],
        work=work,
        elapsed_ms=(perf_counter() - start) * 1000,
        qualification=result["qualification"],
        coverage_reason="Complete cached result for this corpus generation and exact query policy.",
    )
