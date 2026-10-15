"""Statistics-based enumeration and nonnegative, measured operator cost fitting."""

import math
from time import perf_counter

import numpy as np
from scipy.optimize import nnls

from .executor import select_posting
from .models import PLANS, Work

FEATURES = ("setup", "scan", "fetch", "posting", "topk_work", "cover_decode", "seek")


def features(plan, work, k):
    return np.asarray(
        [
            1,
            work.scanned,
            work.fetches,
            work.postings,
            work.sorted_rows * math.log2(k + 1),
            work.scanned if plan == "P04" else 0,
            work.seeks,
        ],
        dtype="float64",
    )


class CostModel:
    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype="float64")
        if (
            self.weights.shape != (len(FEATURES),)
            or not np.isfinite(self.weights).all()
            or (self.weights < 0).any()
        ):
            raise ValueError("Expected finite nonnegative calibrated operator costs")

    @classmethod
    def fit(cls, samples):
        x = np.asarray([features(s["plan"], Work.model_validate(s["work"]), s["k"]) for s in samples])
        y = np.asarray([s["elapsed_ms"] for s in samples])
        scale = np.maximum(np.linalg.norm(x, axis=0), 1e-12)
        coefficients, _ = nnls(x / scale, y)
        return cls(coefficients / scale)

    def predict(self, plan, work, k):
        return float(features(plan, work, k) @ self.weights)

    def as_dict(self):
        return {name: float(value) for name, value in zip(FEATURES, self.weights)}


def cardinality(store, q, *, correlated=True):
    s = store.stats[store.group(q)]
    n = s["n"]
    direction, demand = q.ordered_requirement or (q.direction, q.k)
    if correlated:
        parts = s["rank_bins"] if direction == "higher" else list(reversed(s["rank_bins"]))
    else:
        parts = [{"n": n, "counts": s["counts"], "valid": sum(b["valid"] for b in s["rank_bins"])}]
    eligible, prefix_rows, remaining = 0.0, 0.0, float(demand)
    for part in parts:
        p = 1.0
        for f, v in q.filters.items():
            p *= part["counts"][f].get(v, 0) / part["n"]
        if not q.include_conflicts:
            p *= part["valid"] / part["n"]
        accepted = part["n"] * p
        eligible += accepted
        if remaining > 0:
            prefix_rows += min(part["n"], remaining / p) if p > 0 else part["n"]
            remaining -= accepted
    posting = select_posting(store, q)
    posting_n = n if posting is None else s["counts"][posting[0]].get(posting[1], 0)
    return n, eligible, min(n, prefix_rows), posting_n


def estimate(store, q, plan, *, correlated=True, cardinalities=None):
    n, eligible, ordered_prefix, posting_n = cardinalities or cardinality(store, q, correlated=correlated)
    if plan == "P01":
        return Work(
            scanned=n, fetches=n, sorted_rows=math.ceil(eligible) if q.operation == "topk" else 0, seeks=1
        )
    if plan == "P02":
        return Work(
            scanned=posting_n,
            fetches=posting_n,
            postings=posting_n if q.filters else 0,
            sorted_rows=math.ceil(eligible) if q.operation == "topk" else 0,
            seeks=1,
        )
    scanned = math.ceil(ordered_prefix) if q.ordered_requirement else n
    return Work(scanned=scanned, fetches=scanned if plan == "P03" else 0, seeks=1)


def choose(store, q, model, *, correlated=True):
    start = perf_counter()
    store.validate(q)
    candidates = []
    cardinalities = cardinality(store, q, correlated=correlated)
    for pid, plan in PLANS.items():
        if not plan.supports(q):
            continue
        work = estimate(store, q, pid, correlated=correlated, cardinalities=cardinalities)
        candidates.append(
            {
                "plan": pid,
                "operators": plan.operators_for(q),
                "ordered_requirement": {
                    "direction": q.ordered_requirement[0],
                    "qualifying_rows": q.ordered_requirement[1],
                }
                if plan.ordered and q.ordered_requirement
                else None,
                "estimated_work": work.model_dump(),
                "estimated_ms": model.predict(pid, work, q.k),
                "exact": plan.exact,
            }
        )
    from .reuse import available

    for pid, operator in (("P11", "MaterializedSummary"), ("P12", "VersionedQueryCache")):
        if available(store, q, pid):
            work = Work(seeks=1)
            candidates.append(
                {
                    "plan": pid,
                    "operators": (operator,),
                    "estimated_work": work.model_dump(),
                    "estimated_ms": model.predict(pid, work, q.k),
                    "exact": True,
                }
            )
    selected = min(candidates, key=lambda c: c["estimated_ms"])
    return {
        "selected": selected["plan"],
        "planning_ms": (perf_counter() - start) * 1000,
        "candidates": candidates,
        "statistics": "rank-block histograms" if correlated else "global independence",
    }
