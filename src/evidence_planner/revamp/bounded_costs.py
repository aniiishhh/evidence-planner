"""One pooled, calibration-only cost fit with bounded development validation."""

import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import nnls

from evidence_planner.revamp import native_costs as costs
from evidence_planner.revamp.grounded_query import Step
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/revamp/final-costs-v1")


def workload(api):
    """Keep families/splits fixed before timings; systematic selection within each."""
    pool = costs.workload(api)
    output = []
    budgets = {
        "calibration": {"numerical": 3, "attribute": 2, "semantic": 2, "hybrid": 2},
        "validation": {"numerical": 2, "attribute": 1, "semantic": 2, "hybrid": 2},
    }
    for split, groups in budgets.items():
        for family, limit in groups.items():
            candidates = [
                item
                for item in pool
                if item[0] == split
                and (
                    ("attribute" if item[1].attribute_filters else "numerical")
                    if isinstance(item[1], Step)
                    else item[1].kind
                )
                == family
            ]
            if not candidates:
                continue
            if family == "numerical" and split == "calibration":
                chosen = []
                for operation in ["max", "lookup", "count"]:
                    candidate = next((c for c in candidates if c[1].operation == operation), None)
                    if candidate is not None:
                        chosen.append(candidate)
                remaining = [c for c in candidates if c not in chosen]
                chosen.extend(remaining[: max(0, limit - len(chosen))])
            else:
                chosen = [
                    candidates[i]
                    for i in np.linspace(0, len(candidates) - 1, min(limit, len(candidates)), dtype=int)
                ]
            output.extend(chosen[:limit])
    return output


def measure(descriptor):
    api = EvidenceAPI(Path.cwd(), descriptor_path=descriptor)
    try:
        api.cost_model = None
        identity = costs.identity(api)
        cases = workload(api)
        frozen = [
            {"split": split, "type": type(q).__name__, "query": q.model_dump(), "vector": pos}
            for split, q, pos in cases
        ]
        bindings = {
            "identity": identity,
            "descriptor": descriptor,
            "workload_sha256": digest(frozen),
            "repetitions": 2,
        }
        path = ROOT / (identity + "-samples.json")
        saved = read(path) if path.exists() else {"bindings": bindings, "rows": []}
        if saved["bindings"] != bindings:
            raise ValueError("Frozen cost pass changed; use another run version")
        atomic_json(ROOT / (identity + "-workload.json"), frozen)
        rows = saved["rows"]
        for index, (split, q, pos) in enumerate(cases):
            if index < len(rows):
                continue
            rng = np.random.default_rng(510 + index)
            vec = api.vectors.vectors[pos] if pos is not None else None
            plans = [p for p in api.plans(q) if p["eligible"]]
            samples = {p["id"]: [] for p in plans}
            signature = None
            for _ in range(2):
                for plan in rng.permutation(plans):
                    result = api.execute(q, plan["id"], vec)
                    if signature is not None and result["signature"] != signature:
                        raise ValueError("Eligible cost alternatives disagree")
                    signature = result["signature"]
                    samples[plan["id"]].append(result["observed_ms"])
            rows.append(
                {
                    "split": split,
                    "query": frozen[index],
                    "family": ("attribute" if q.attribute_filters else "numerical")
                    if isinstance(q, Step)
                    else q.kind,
                    "plans": [
                        {
                            "id": p["id"],
                            "features": costs.vector(api, q, p["id"]).tolist(),
                            "samples_ms": samples[p["id"]],
                            "median_ms": median(samples[p["id"]]),
                        }
                        for p in plans
                    ],
                }
            )
            atomic_json(path, {"bindings": bindings, "rows": rows})
            print(
                json.dumps(
                    {"descriptor": descriptor, "completed_cases": index + 1, "total_cases": len(cases)}
                ),
                flush=True,
            )
        if costs.identity(api) != identity:
            raise RuntimeError("Runtime changed during cost pass; samples cannot activate")
        return {
            "descriptor": descriptor,
            "identity": identity,
            "generation_id": api.descriptor["generation_id"],
            "rows": rows,
        }
    finally:
        api.close()


def fit(samples):
    training = [
        p for s in samples for row in s["rows"] if row["split"] == "calibration" for p in row["plans"]
    ]
    x = np.asarray([p["features"] for p in training])
    y = np.asarray([p["median_ms"] for p in training])
    scales = np.maximum(x.max(axis=0), 1)
    floor = np.zeros(len(costs.FEATURES))
    for route in costs.ROUTES:
        values = [p["median_ms"] for p in training if p["id"] == route]
        if values:
            floor[costs.FEATURES.index(route)] = 0.1 * min(values)
    # Prespecified relative residual weighting prevents long global scans from
    # overwhelming submillisecond access choices. No validation timings enter fit.
    weight = 1 / np.maximum(y, 0.1)
    residual, _ = nnls(
        np.vstack([(x / scales) * weight[:, None], np.eye(len(costs.FEATURES)) * 1e-7]),
        np.r_[np.maximum(0, y - x @ floor) * weight, np.zeros(len(costs.FEATURES))],
    )
    return residual / scales + floor, floor


def run(descriptors):
    ROOT.mkdir(parents=True, exist_ok=True)
    samples = [measure(d) for d in descriptors]
    weights, floor = fit(samples)
    training_bindings = [{"identity": s["identity"], "generation_id": s["generation_id"]} for s in samples]
    reports = []
    for sample in samples:
        validation = []
        routes = Counter()
        for row in sample["rows"]:
            if row["split"] != "validation":
                continue
            chosen = min(row["plans"], key=lambda p: float(np.asarray(p["features"]) @ weights))
            fastest = min(row["plans"], key=lambda p: p["median_ms"])
            prediction = max(0.000001, float(np.asarray(chosen["features"]) @ weights))
            routes[chosen["id"]] += 1
            validation.append(
                {
                    "family": row["family"],
                    "chosen": chosen["id"],
                    "fastest": fastest["id"],
                    "chosen_ms": chosen["median_ms"],
                    "fastest_ms": fastest["median_ms"],
                    "predicted_ms": prediction,
                    "regret_ratio": chosen["median_ms"] / fastest["median_ms"],
                    "prediction_ratio_error": max(
                        prediction / chosen["median_ms"], chosen["median_ms"] / prediction
                    ),
                    "prediction_absolute_error_ms": abs(prediction - chosen["median_ms"]),
                }
            )
        report = {
            "identity": sample["identity"],
            "generation_id": sample["generation_id"],
            "features": list(costs.FEATURES),
            "weights": weights.tolist(),
            "setup_floors_ms": {r: float(floor[costs.FEATURES.index(r)]) for r in costs.ROUTES},
            "status": "measured_bounded_pooled_v1",
            "training_bindings": training_bindings,
            "pooled_calibration_queries": sum(
                row["split"] == "calibration" for item in samples for row in item["rows"]
            ),
            "repetitions": 2,
            "calibration_queries": sum(r["split"] == "calibration" for r in sample["rows"]),
            "validation_queries": len(validation),
            "routes": dict(routes),
            "validation": validation,
            "within_20_percent": sum(v["regret_ratio"] <= 1.2 for v in validation),
            "median_regret_ratio": median(v["regret_ratio"] for v in validation),
            "median_prediction_ratio_error": median(v["prediction_ratio_error"] for v in validation),
            "median_prediction_absolute_error_ms": median(
                v["prediction_absolute_error_ms"] for v in validation
            ),
            "qualification": "Bounded, reused development workloads, warm loaded resources, all eligible physical outputs agree. Calibration-only pooled relative-error fit. Operator/materialization timings exclude model/network latency and planning; no untouched confirmation claim.",
        }
        api = EvidenceAPI(Path.cwd(), descriptor_path=sample["descriptor"])
        try:
            if costs.identity(api) != sample["identity"]:
                raise RuntimeError("Runtime changed; model activation refused")
            path = costs.path(api)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(path, report)
            api.cost_model = report
            planning = []
            for split, q, _ in workload(api):
                if split != "validation":
                    continue
                start = perf_counter()
                plans = api.plans(q)
                selected = min(
                    (p for p in plans if p["eligible"]), key=lambda p: (p["estimated_cost_units"], p["id"])
                )
                planning.append({"selected": selected["id"], "planning_ms": (perf_counter() - start) * 1000})
            report["planning"] = planning
            atomic_json(path, report)
        finally:
            api.close()
        reports.append({"descriptor": sample["descriptor"], **report})
        atomic_json(ROOT / "report.json", reports)
        print(
            json.dumps(
                {
                    "descriptor": sample["descriptor"],
                    "routes": report["routes"],
                    "within_20_percent": report["within_20_percent"],
                    "validation_queries": report["validation_queries"],
                    "median_regret": report["median_regret_ratio"],
                    "median_prediction_factor_error": report["median_prediction_ratio_error"],
                }
            ),
            flush=True,
        )
    return reports
