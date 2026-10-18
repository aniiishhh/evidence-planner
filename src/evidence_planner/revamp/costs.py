"""Measured, generation-bound initial cost model with a frozen calibration/validation split."""

import inspect
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import nnls

from evidence_planner.revamp import analytical
from evidence_planner.revamp.query import Query
from evidence_planner.revamp.source_adapter import digest, sha

FEATURES = (
    "numeric_setup",
    "vector_setup",
    "join_setup",
    "scan_records",
    "posting_records",
    "cover_entries",
    "vector_million_dimensions",
    "subset_million_dimensions",
    "source_witnesses",
    "group_rows",
)


def implementation(api):
    return digest(
        {
            "features": sha(__file__),
            "analytical": sha(analytical.__file__),
            "operators": {
                name: inspect.getsource(getattr(type(api), name))
                for name in ("plans", "_numeric", "execute", "source", "measurement", "_bounded")
            },
        }
    )


def features(api, q, plan):
    out = dict.fromkeys(FEATURES, 0.0)
    m = api.store.stats["kinds"]["measurement"]
    if q.kind == "numerical":
        g = api.groups[q.group_id]
        if q.relation_kind == "configuration":
            m = api.store.stats["kinds"]["configuration"]
        full = (
            q.operation in analytical.OPS
            or bool(q.group_by)
            or bool(q.row_contains or q.row_filters or q.exclude_rows or q.lower or q.upper)
        )
        entries = g["count"] if full or q.operation == "lookup" else min(g["count"], q.limit)
        out["numeric_setup"] = 1
        out["scan_records"] = m if plan == "N_SCAN" else 0
        out["posting_records"] = (
            g.get("parent_count", api.region_sizes[g["region_id"]]) if plan == "N_POST" else 0
        )
        out["cover_entries"] = entries if plan == "N_ORDER" else 0
        out["source_witnesses"] = min(
            g["count"], 6 if q.group_by else 2 if q.operation in analytical.OPS else q.limit
        )
        out["group_rows"] = g["count"] if q.operation in analytical.OPS or q.group_by else 0
    else:
        n = len(api.vectors.ids)
        subset = sum(
            count
            for (pid, label), count in api.vector_label_counts.items()
            if (not q.paper_ids or pid in q.paper_ids) and (not q.labels or label in q.labels)
        )
        p05 = plan.startswith("P05")
        out["vector_setup"] = 1
        out["vector_million_dimensions"] = (subset if p05 else n) * api.vectors.vectors.shape[1] / 1e6
        out["subset_million_dimensions"] = subset * api.vectors.vectors.shape[1] / 1e6 if p05 else 0
        out["source_witnesses"] = min(q.limit, subset)
        if q.kind == "hybrid":
            out["join_setup"] = 1
            # A corpus/representation-specific prior, rather than fixed 24 rows per result.
            eligible = [
                v
                for key, v in api.join_priors.items()
                if (not q.paper_ids or key[0] in q.paper_ids) and (not q.labels or key[1] in q.labels)
            ]
            prior = sum(eligible) / len(eligible) if eligible else 0
            rows = min(m, q.limit * prior)
            out["scan_records"] = m if plan.endswith("SCAN") else 0
            out["posting_records"] = rows if plan.endswith("POST") else 0
            out["source_witnesses"] += rows
    return np.asarray([out[f] for f in FEATURES], dtype="float64")


def load(api):
    path = Path("artifacts/revamp/cost-models") / (api.descriptor["generation_id"] + ".json")
    if not path.exists():
        return None
    model = json.loads(path.read_text())
    if model["generation_id"] != api.descriptor["generation_id"] or model["implementation"] != implementation(
        api
    ):
        return None  # Explicitly exposed as uncalibrated; never reuse incompatible weights.
    return model


def estimate(api, q, plan):
    return max(0.000001, float(features(api, q, plan) @ np.asarray(api.cost_model["weights"])))


def workload(api):
    """Operator workload, not the 26 source-QA questions or their answer labels."""
    splits = {"calibration": [], "validation": []}
    groups = sorted((g for g in api.groups.values() if not g.get("relation")), key=lambda g: g["id"])
    for index, g in enumerate(groups[:64]):
        split = "calibration" if index % 3 else "validation"
        op = ("min", "max", "sum", "mean", "count")[index % 5]
        splits[split].append(
            Query(
                question="operator calibration probe",
                kind="numerical",
                paper_ids=(g["paper_id"],),
                group_id=g["id"],
                operation=op,
                direction="lower" if op == "min" else "higher",
            )
        )
        if index % 8 == 0 and g["row_labels"]:
            splits[split].append(
                Query(
                    question="literal-row operator probe",
                    kind="numerical",
                    paper_ids=(g["paper_id"],),
                    group_id=g["id"],
                    operation="lookup",
                    row_contains=g["row_labels"][0],
                )
            )
    relations = sorted(
        (g for g in api.groups.values() if g.get("relation") == "configuration"), key=lambda g: g["id"]
    )
    for index, g in enumerate(relations[:12]):
        splits["validation" if index % 3 == 0 else "calibration"].append(
            Query(
                question="source-configuration operator probe",
                kind="numerical",
                paper_ids=(g["paper_id"],),
                group_id=g["id"],
                relation_kind="configuration",
                operation="count" if index % 2 else "count_distinct",
                distinct_field="model_size",
            )
        )
    papers = list(api.papers)
    for phase, (split, ks) in enumerate((("calibration", (1, 4, 8)), ("validation", (2, 5)))):
        for i, pid in enumerate([None, *papers[:4]]):
            for k in ks:
                for kind in ("semantic", "hybrid"):
                    q = Query(
                        question="stored-vector operator probe",
                        kind=kind,
                        paper_ids=(pid,) if pid else (),
                        labels=("passage",) if kind == "hybrid" else (),
                        group_id=None,
                        operation="evidence",
                        limit=k,
                    )
                    splits[split].append((q, (phase * 31 + i * 7 + k) % len(api.vectors.ids)))
    return splits


def calibrate(api, *, repetitions=3):
    api.cost_model = None
    defined = workload(api)
    frozen = {
        name: [
            {
                "query": (r[0] if isinstance(r, tuple) else r).model_dump(),
                "vector_position": r[1] if isinstance(r, tuple) else None,
            }
            for r in rows
        ]
        for name, rows in defined.items()
    }
    root = Path("artifacts/revamp/cost-models")
    root.mkdir(parents=True, exist_ok=True)
    # Persist the split before fitting or measuring outcomes.
    (root / (api.descriptor["generation_id"] + "-workload.json")).write_text(
        json.dumps(frozen, indent=2) + "\n"
    )
    measured = {"calibration": [], "validation": []}
    rng = np.random.default_rng(510)
    for split, rows in defined.items():
        for item in rows:
            q, pos = item if isinstance(item, tuple) else (item, None)
            vector = api.vectors.vectors[pos] if pos is not None else None
            plans = [p for p in api.plans(q) if p["eligible"]]
            samples = {p["id"]: [] for p in plans}
            signatures = []
            for _ in range(repetitions):
                for p in rng.permutation(plans):
                    result = api.execute(q, p["id"], vector)
                    samples[p["id"]].append(result["observed_ms"])
                    signatures.append(result["signature"])
            if any(s != signatures[0] for s in signatures):
                raise ValueError("Cost workload physical alternatives disagree")
            measured[split].append(
                {
                    "query": q.model_dump(),
                    "plans": [
                        {
                            "id": p["id"],
                            "features": features(api, q, p["id"]).tolist(),
                            "median_ms": median(samples[p["id"]]),
                            "samples_ms": samples[p["id"]],
                        }
                        for p in plans
                    ],
                }
            )
    training = [p for r in measured["calibration"] for p in r["plans"]]
    x = np.asarray([p["features"] for p in training])
    y = np.asarray([p["median_ms"] for p in training])
    scales = np.maximum(np.max(x, axis=0), 1)
    weights, _ = nnls(
        np.vstack([x / scales, np.eye(len(FEATURES)) * 1e-7]), np.concatenate([y, np.zeros(len(FEATURES))])
    )
    weights /= scales
    evaluation = []
    routes = Counter()
    for r in measured["validation"]:
        plans = r["plans"]
        chosen = min(plans, key=lambda p: float(np.asarray(p["features"]) @ weights))
        fastest = min(plans, key=lambda p: p["median_ms"])
        predicted = float(np.asarray(chosen["features"]) @ weights)
        routes[chosen["id"]] += 1
        evaluation.append(
            {
                "kind": r["query"]["kind"],
                "operation": r["query"]["operation"],
                "chosen": chosen["id"],
                "fastest": fastest["id"],
                "predicted_ms": predicted,
                "chosen_ms": chosen["median_ms"],
                "fastest_ms": fastest["median_ms"],
                "regret_ms": chosen["median_ms"] - fastest["median_ms"],
                "regret_ratio": chosen["median_ms"] / fastest["median_ms"],
            }
        )
    report = {
        "generation_id": api.descriptor["generation_id"],
        "implementation": implementation(api),
        "features": FEATURES,
        "weights": weights.tolist(),
        "workload_sha256": digest(frozen),
        "status": "measured_initial_M8a",
        "target": "operator_plus_source_materialization_ms",
        "state": "warm reused read-only handles; request-local caches start empty; randomized path order",
        "calibration_queries": len(measured["calibration"]),
        "validation_queries": len(evaluation),
        "repetitions": repetitions,
        "routes": dict(routes),
        "validation": evaluation,
        "within_20_percent": sum(e["regret_ratio"] <= 1.2 for e in evaluation),
        "median_regret_ratio": median(e["regret_ratio"] for e in evaluation),
        "qualification": "Development operator validation on this real-paper generation. Not source-QA accuracy, cold end-to-end speedup, or mock-scale M11 validation.",
    }
    (root / (api.descriptor["generation_id"] + "-measurements.json")).write_text(
        json.dumps(measured, indent=2) + "\n"
    )
    (root / (api.descriptor["generation_id"] + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    api.cost_model = report
    return report
