"""Instrumented numerical operators; no LLM is allowed to perform arithmetic."""

import heapq
import json
import math
from itertools import chain
from time import perf_counter

from .models import PLANS, Execution, Query, Work
from .storage import Store, prefix


def ranking(q, row):
    return ((-row["value"] if q.direction == "higher" else row["value"]), row["id"])


def select_posting(store, q):
    counts = store.stats[store.group(q)]["counts"]
    if not q.filters:
        return None
    field = min(q.filters, key=lambda f: counts[f].get(q.filters[f], 0))
    return field, q.filters[field]


def execute(store: Store, q: Query, plan: str, *, adaptive_budget=None) -> Execution:
    start = perf_counter()
    store.validate(q)
    if plan in ("P11", "P12"):
        from .reuse import execute_reuse

        return execute_reuse(store, q, plan)
    if plan not in PLANS or not PLANS[plan].supports(q):
        raise ValueError(f"Plan {plan} is not applicable to {q.operation}")
    work = Work()
    matches = []
    seen = set()
    ordered = plan in ("P03", "P04")
    requirement = q.ordered_requirement
    transition_ms = 0.0

    def fetch(oid):
        raw = store.get(oid)
        work.fetches += 1
        work.bytes_read += len(raw)
        return json.loads(raw)

    def posting_rows():
        selected = select_posting(store, q)
        if selected is None:
            work.seeks += 1
            for key, _ in store.scan(store.group_prefix(q)):
                from urllib.parse import unquote

                yield unquote(key.rsplit(b"/", 1)[-1].decode())
        else:
            work.seeks += 1
            for _, value in store.scan(prefix("posting", *q.scope, q.metric_id, *selected)):
                work.postings += 1
                yield value.decode()

    if plan == "P02":
        candidates = ((oid, None) for oid in posting_rows())
    elif ordered:
        work.seeks += 1
        candidates = (
            (None if plan == "P04" else raw.decode(), raw)
            for _, raw in store.scan(
                prefix(
                    "cover" if plan == "P04" else "score",
                    *q.scope,
                    q.metric_id,
                    requirement[0] if requirement else q.direction,
                )
            )
        )
    else:
        from urllib.parse import unquote

        work.seeks += 1
        candidates = (
            (unquote(key.rsplit(b"/", 1)[-1].decode()), None) for key, _ in store.scan(store.group_prefix(q))
        )

    for oid, raw in candidates:
        work.scanned += 1
        if plan == "P04":
            work.bytes_read += len(raw)
            row = json.loads(raw)
        else:
            row = fetch(oid)
        if adaptive_budget is not None:
            seen.add(row["id"])
        if q.matches(row):
            matches.append(row)
            if ordered and requirement and len(matches) == requirement[1]:
                break
        if adaptive_budget is not None and ordered and work.scanned >= adaptive_budget:
            # Switch once to a posting semijoin. Preserve visited work and matches.
            work.switches += 1
            transition_start = perf_counter()
            fallback = iter(posting_rows())
            first = next(fallback, None)
            transition_ms += (perf_counter() - transition_start) * 1000
            for extra_id in chain(() if first is None else (first,), fallback):
                if extra_id in seen:
                    continue
                work.scanned += 1
                extra = fetch(extra_id)
                if q.matches(extra):
                    matches.append(extra)
            ordered = False
            break
    witnesses = []
    if q.operation == "topk":
        if not ordered:
            work.sorted_rows += len(matches)
            matches = heapq.nsmallest(q.k, matches, key=lambda r: ranking(q, r))
        ids, value = [r["id"] for r in matches], None
    else:
        vals = [r["value"] for r in matches]
        ids = []
        value = {
            "count": lambda: len(vals),
            "sum": lambda: math.fsum(vals),
            "mean": lambda: math.fsum(vals) / len(vals) if vals else None,
            "min": lambda: min(vals) if vals else None,
            "max": lambda: max(vals) if vals else None,
        }[q.aggregate]()
        if q.aggregate in ("min", "max") and matches:
            witnesses = [min(row["id"] for row in matches if row["value"] == value)]
    return Execution(
        plan=plan,
        query_hash=q.fingerprint,
        ids=ids,
        witness_ids=witnesses,
        switch_setup_and_first_candidate_ms=transition_ms,
        value=value,
        work=work,
        coverage_reason=(
            f"Complete {requirement[0]} score index established the result after {requirement[1]} qualifying row(s)."
            if ordered and requirement and len(matches) == requirement[1]
            else "Complete enumeration of the eligible stored scope or posting set, including any retained pre-switch work."
        ),
        elapsed_ms=(perf_counter() - start) * 1000,
    )
