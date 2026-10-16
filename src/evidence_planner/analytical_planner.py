"""Separately calibrated analytical access paths; no legacy reuse eligibility."""

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import nnls

from .analytical_access import (
    ANALYTICAL_PLANS,
    cursor_position,
    execute_analytical,
    generation,
    normalized_query,
)
from .analytical_contracts import ANALYTICAL_PROTOCOL, AnalyticalQuery, AnalyticalWork
from .analytical_statistics import estimate_population, posting_size, validate_statistics

FEATURES = (
    "setup_P01",
    "setup_P02",
    "setup_P03",
    "setup_P04",
    "scan",
    "fetch",
    "postings",
    "heap",
    "cover_rows",
    "value_tests",
    "cursor_tests",
    "rational_additions",
    "seeks",
)
IMPLEMENTATION = (
    "analytical_contracts.py",
    "analytical_access.py",
    "analytical_statistics.py",
    "analytical_planner.py",
    "models.py",
    "storage.py",
)


def implementation():
    return {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in IMPLEMENTATION
    }


def features(plan, work, demand):
    w = work if isinstance(work, dict) else work.model_dump()
    return np.asarray(
        [
            *[float(plan == p) for p in ANALYTICAL_PLANS],
            w["scanned"],
            w["fetches"],
            w["postings"],
            w["sorted_rows"] * math.log2((demand or 1) + 1),
            w["scanned"] if plan == "P04" else 0,
            w["value_tests"],
            w["cursor_tests"],
            w["rational_additions"],
            w["seeks"],
        ],
        dtype="float64",
    )


class AnalyticalCosts:
    def __init__(self, coefficients):
        self.weights = np.asarray([coefficients[f] for f in FEATURES], dtype="float64")
        if not np.isfinite(self.weights).all() or (self.weights < 0).any():
            raise ValueError("Analytical costs must be finite, nonnegative measured coefficients")

    @classmethod
    def fit(cls, samples):
        x = np.asarray([features(s["plan"], s["work"], s["demand"]) for s in samples])
        y = np.asarray([s["elapsed_ms"] for s in samples])
        scales = np.maximum(np.linalg.norm(x, axis=0), 1e-12)
        coefficients, _ = nnls(x / scales, y)
        return cls(dict(zip(FEATURES, coefficients / scales, strict=True)))

    def predict(self, plan, work, demand):
        return float(features(plan, work, demand) @ self.weights)

    def as_dict(self):
        return dict(zip(FEATURES, map(float, self.weights), strict=True))


def estimate_work(store, q, plan, population):
    n, eligible, ordered = population["scope"], population["eligible"], population["ordered_scan"]
    if plan == "P01":
        scanned, postings, seeks = n, 0, 1
    elif plan == "P02":
        seeks = 1
        if q.operation == "difference":
            sizes, posting_counts = [], []
            for operand in (q.left, q.right):
                filters = dict(q.filters)
                contradiction = any(k in filters and filters[k] != v for k, v in operand.filters.items())
                filters.update(operand.filters)
                size = (
                    0 if contradiction else 1 if operand.observation_id else posting_size(store, q, filters)
                )
                sizes.append(size)
                posting_counts.append(size if filters and not operand.observation_id else 0)
            scanned = min(n, sum(sizes))
            postings, seeks = sum(posting_counts), sum(not o.observation_id for o in (q.left, q.right))
        else:
            scanned = posting_size(store, q, q.filters)
            postings = scanned if q.filters else 0
    else:
        scanned, postings, seeks = ordered, 0, 1
    scanned = math.ceil(scanned)
    work = AnalyticalWork(
        scanned=scanned,
        fetches=scanned if plan != "P04" else 0,
        postings=math.ceil(postings),
        seeks=seeks,
        interval_seeks=int(plan in ("P03", "P04")),
        metadata_reads=1,
    )
    if plan in ("P01", "P02"):
        work.value_tests = scanned if q.bounds else 0
        work.cursor_tests = math.ceil(min(scanned, eligible)) if q.after else 0
        work.sorted_rows = math.ceil(min(scanned, eligible)) if q.operation in ("topk", "range") else 0
    if q.operation == "aggregate" and q.aggregate in ("sum", "mean"):
        work.rational_additions = math.ceil(min(scanned, eligible))
    elif q.operation == "difference":
        work.rational_additions = sum(
            min(scanned, 1 if o.observation_id else posting_size(store, q, o.filters))
            for o in (q.left, q.right)
            if o.aggregate in ("single", "sum", "mean")
        )
    if q.after:
        work.fetches += 1
        work.metadata_reads += 1
    return work


def operators(q, plan):
    source = {
        "P01": ["ScopeScan", "Fetch"],
        "P02": ["PostingScan", "Fetch"],
        "P03": ["IntervalSeek", "ScoreScan", "Fetch"],
        "P04": ["IntervalSeek", "CoveringScan"],
    }[plan]
    operation = (
        "ExactDifference"
        if q.operation == "difference"
        else "RangePage"
        if q.operation == "range"
        else q.aggregate.title()
        if q.operation == "aggregate"
        else "NumericalTopK"
    )
    return source + ["Filter", operation]


class AnalyticalPlanner:
    def __init__(self, costs=None, statistics=None, provenance=None):
        self.costs, self.statistics = costs, statistics or {}
        self.provenance = provenance

    @classmethod
    def from_artifacts(cls, root, stores):
        root = Path(root)
        final = root / "artifacts/evaluation/analytical-v1"
        if not (final / "model.json").exists():
            return cls()
        model = json.loads((final / "model.json").read_text())
        summary = json.loads((final / "summary.json").read_text())
        if (
            summary.get("status") != "complete"
            or model["implementation"] != implementation()
            or hashlib.sha256((final / "model.json").read_bytes()).hexdigest() != summary["model_sha256"]
        ):
            raise ValueError("Analytical model or implementation changed after evaluation")
        if hashlib.sha256((final / "workloads.json").read_bytes()).hexdigest() != model["workloads_sha256"]:
            raise ValueError("Analytical workload binding changed")
        if (
            hashlib.sha256((final / "evaluation.json").read_bytes()).hexdigest()
            != summary["evaluation_sha256"]
        ):
            raise ValueError("Analytical evaluation report changed")
        statistics = {}
        for name, store in stores.items():
            path = final / "statistics" / (generation(store) + ".json")
            if path.exists():
                if hashlib.sha256(path.read_bytes()).hexdigest() != model["statistics_sha256"].get(path.name):
                    raise ValueError("Analytical statistics sidecar changed")
                statistics[generation(store)] = validate_statistics(store, json.loads(path.read_text()))
        return cls(
            AnalyticalCosts(model["coefficients"]),
            statistics,
            {"study": "analytical-v1", "model_sha256": summary["model_sha256"]},
        )

    def choose(self, store, query):
        start = perf_counter()
        q, _ = normalized_query(store, query)
        cursor = cursor_position(store, q, AnalyticalWork())
        stats = self.statistics.get(generation(store))
        population = estimate_population(store, q, stats, cursor) if stats else None
        calibrated = self.costs is not None and population is not None
        candidates = []
        for plan in ANALYTICAL_PLANS:
            work = estimate_work(store, q, plan, population) if calibrated else None
            candidates.append(
                {
                    "plan": plan,
                    "operators": operators(q, plan),
                    "exact": True,
                    "estimated_work": work.model_dump() if work else None,
                    "estimated_ms": self.costs.predict(plan, work, q.demand) if calibrated else None,
                }
            )
        chosen = min(candidates, key=lambda c: c["estimated_ms"])["plan"] if calibrated else "P01"
        return {
            "selected": chosen,
            "kind": "numerical",
            "protocol": ANALYTICAL_PROTOCOL,
            "candidates": candidates,
            "planning_ms": (perf_counter() - start) * 1000,
            "statistics": "offline value boundaries + rank-block marginal frequencies"
            if stats
            else "unavailable",
            "estimated_population": population,
            "calibration": self.provenance if calibrated else None,
            "fallback": None
            if calibrated
            else "No matching calibrated analytical model/statistics; exact full scan.",
            "rejected_reuse": "Legacy P11/P12 contracts do not cover bounds, pages or two-operand arithmetic.",
        }

    def run(self, query, *, store, **_):
        explain = self.choose(store, query)
        return {"explain": explain, "execution": execute_analytical(store, query, explain["selected"])}


class PlannerFacade:
    """Typed entry point preserving the legacy planner and its cache lifecycle."""

    def __init__(self, base, analytical):
        self.base, self.analytical = base, analytical

    @property
    def calibration_provenance(self):
        return dict(getattr(self.base, "calibration_provenance", {}), analytical=self.analytical.provenance)

    def run(self, query, **kwargs):
        return (self.analytical if isinstance(query, AnalyticalQuery) else self.base).run(query, **kwargs)
