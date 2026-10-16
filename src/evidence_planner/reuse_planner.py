"""Measured payload costs for reuse, without changing frozen non-reuse operators."""

from contextlib import contextmanager
from time import perf_counter

import numpy as np
from scipy.optimize import nnls

from .engine import UnifiedPlanner
from .models import Query
from .reuse import key


@contextmanager
def probe_entries(store):
    if getattr(store, "_reuse_probes", None) is not None:
        raise RuntimeError("Reuse planning probes cannot be nested on one store")
    store._reuse_probes = {}
    try:
        yield store._reuse_probes
    finally:
        del store._reuse_probes


class ReuseCosts:
    features = ("setup", "payload_bytes")

    def __init__(self, coefficients):
        self.coefficients = {p: np.asarray(coefficients[p], dtype=float) for p in ("P11", "P12")}
        if any(
            c.shape != (2,) or not np.isfinite(c).all() or (c < 0).any() or not c.any()
            for c in self.coefficients.values()
        ):
            raise ValueError("Reuse requires finite, positive measured setup/payload costs")

    @classmethod
    def fit(cls, rows):
        coefficients = {}
        for plan in ("P11", "P12"):
            subset = [r for r in rows if r["plan"] == plan]
            if not subset:
                raise ValueError("Both reuse paths need calibration")
            x = np.asarray([[1, r["payload_bytes"]] for r in subset], dtype=float)
            scale = np.maximum(np.linalg.norm(x, axis=0), 1e-12)
            coeff, _ = nnls(x / scale, np.asarray([r["elapsed_ms"] for r in subset]))
            coefficients[plan] = coeff / scale
        return cls(coefficients)

    def predict(self, plan, payload_bytes):
        return float(self.coefficients[plan] @ [1, payload_bytes])

    def as_dict(self):
        return {p: c.tolist() for p, c in self.coefficients.items()}


class ReusePlanner(UnifiedPlanner):
    def __init__(self, *, reuse_costs, **kwargs):
        super().__init__(**kwargs)
        self.reuse_costs = reuse_costs

    @classmethod
    def from_base(cls, base, reuse_costs):
        planner = cls(
            numerical=base.numerical,
            vector_report=base.vector_report,
            hybrid_report=base.hybrid_report,
            reuse_costs=reuse_costs,
        )
        if hasattr(base, "calibration_provenance"):
            planner.calibration_provenance = dict(base.calibration_provenance)
        return planner

    def _prepare(self, query, **resources):
        store = resources.get("store")
        if not isinstance(query, Query) or store is None or not store.reuse_kinds:
            return super()._prepare(query, **resources)
        started = perf_counter()
        with probe_entries(store) as probes:
            explain, other = super()._prepare(query, **resources)
            for candidate in explain["candidates"]:
                plan = candidate["plan"]
                if plan not in ("P11", "P12"):
                    continue
                payload = probes[key(store, query, "summary" if plan == "P11" else "query-cache")]
                candidate["unfitted_generic_estimate_ms"] = candidate["estimated_ms"]
                candidate["estimated_ms"] = self.reuse_costs.predict(plan, len(payload))
                candidate["estimated_work"]["bytes_read"] = len(payload)
                candidate["cost_scope"] = (
                    "calibrated setup and actual stored payload bytes; availability probes charged to planning"
                )
            explain["selected"] = min(explain["candidates"], key=lambda c: c["estimated_ms"])["plan"]
            explain["planning_ms"] = (perf_counter() - started) * 1000
            explain["reuse_probes"] = {
                "lookups": len(probes),
                "hits": sum(v is not None for v in probes.values()),
                "payload_bytes": sum(len(v) for v in probes.values() if v is not None),
            }
            return explain, other
