"""Measured cost model for the native operators; no QA labels or route targets."""

import json
import platform
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import faiss
import numpy as np
from scipy.optimize import nnls

from evidence_planner.revamp.attribute_access import predicates
from evidence_planner.revamp.cost_features import numerical_bytes, retrieval_profile
from evidence_planner.revamp.grounded_query import AttributeFilter, Selection, Step
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.source_adapter import digest, sha

ROUTES = ("N_SCAN", "N_POST", "N_ORDER", "P05", "P06", "P05_POST", "P05_SCAN", "P06_POST", "P06_SCAN")
FEATURES = (*ROUTES, "scanned", "posted", "covered", "subset_dimensions", "vector_dimensions", "witnesses", "attribute_probes", "attribute_build_rows", "entity_mib", "source_mib", "proof_records", "proof_mib", "metadata_rows", "search_passes", "join_regions", "join_rows", "materialized_mib", "aggregate_rows", "comparison_rows", "projection_rows")
FEATURES = (*FEATURES, 'selection_count', 'source_count', 'selected_rows', 'requested_hits',
            'eligible_vectors', 'eligible_fraction', 'region_filters', 'paper_filters',
            'text_column', 'row_predicates', 'op_lookup', 'op_extrema', 'op_aggregate',
            'op_distinct', 'op_paired', 'op_compare')
FEATURES = (*FEATURES, 'operator_idle_seconds', 'op_hybrid')


def runtime_state(api):
    """One pre-execution snapshot; no result/timing of the proposed operation."""
    now = perf_counter()
    return {'operator_idle_seconds': min(1.0, max(0.0, now - getattr(api, '_last_operator_finished', now)))}


def identity(api):
    return digest(
        {
            "generation": api.descriptor["generation_id"],
            "index": api.native_index.identity,
            "runtime_class": type(api).__module__ + "." + type(api).__qualname__,
            "environment": {"machine": platform.machine(), "python": platform.python_version(),
                            "numpy": np.__version__, "faiss": faiss.__version__,
                            "faiss_threads": faiss.omp_get_max_threads()},
            "code": {
                p.name: sha(p)
                for p in Path(__file__).parent.glob("*.py")
                if p.name
                in {
                    "native_costs.py",
                    "native_ops.py",
                    "native_catalog.py",
                    "native_index.py",
                    "logical.py",
                    "access.py",
                    "semantic_ops.py",
                    "unit_semantics.py",
                    "source_quantities.py",
                    "composite_units.py",
                    "native_compare.py",
                    "grounded_runtime.py",
                    "resources.py",
                    "source_context.py",
                    "attribute_access.py",
                    "cost_features.py",
                    "bounded_costs.py",
                    "cost_regression.py",
                    "planner_study.py",
                }
            },
        }
    )


def work(api, q, plan, *, profile=None):
    out = dict.fromkeys(FEATURES, 0.0)
    out[plan] = 1.0
    if isinstance(q, Step):
        out['selection_count'] = len(q.selections)
        out['source_count'] = len({api.native.columns[api.native.aliases[s.column]]['region_id'] for s in q.selections})
        out['selected_rows'] = sum(len(s.rows) if s.rows else api.native.columns[api.native.aliases[s.column]]['count'] for s in q.selections)
        out['requested_hits'] = q.limit
        out['text_column'] = sum(api.native.columns[api.native.aliases[s.column]]['datatype'] != 'number' for s in q.selections)
        out['row_predicates'] = len(q.row_predicates) + len(q.source_memberships)
        for name, operations in {
            'lookup': {'lookup'}, 'extrema': {'min', 'max', 'top_k'},
            'aggregate': {'sum', 'mean', 'count'}, 'distinct': {'distinct', 'count_distinct'},
            'paired': {'difference', 'percentage_point_change', 'relative_change', 'ratio'}, 'compare': {'compare'},
        }.items():
            out['op_' + name] = float(q.operation in operations)
        for s in q.selections:
            conditions = predicates(q, s)
            g = api.native.columns[api.native.aliases[s.column]]
            kind = "measurement" if g["datatype"] == "number" else "cell"
            selected = len(s.rows) if s.rows else g["count"]
            early = (
                len(q.selections) == 1
                and not s.rows
                and not q.lower
                and not q.upper
                and not q.group_by
                and q.operation in {"min", "max", "top_k"}
                and not conditions
                and not g['excluded_counts']['ineligible']
            )
            n = min(g["count"], q.limit) if early else g["count"]
            out["scanned"] += api.store.stats["kinds"][kind] if plan == "N_SCAN" else 0
            out["posted"] += g["count"] if plan == "N_POST" else 0
            out["covered"] += n if plan == "N_ORDER" else 0
            if conditions:
                out["attribute_probes"] += selected * len(conditions)
                candidates = [api.native.row_aliases[r] for r in s.rows] if s.rows else g["rows"]
                selected = sum(all(api.native.attribute_states[p.attribute_id].get(r) is (p.state == "present") for p in conditions) for r in candidates)
            out["witnesses"] += min(
                selected,
                2 if q.operation in {"count", "mean", "sum", "distinct", "count_distinct"} else q.limit,
            )
        attribute_ids = {p.attribute_id for s in q.selections for p in predicates(q, s)}
        if attribute_ids and plan != "N_POST":
            out["attribute_build_rows"] = sum(len(api.native.attribute_states[aid]) for aid in attribute_ids)
        out['entity_mib'], out['source_mib'], out['proof_records'], out['proof_mib'] = numerical_bytes(api, q, plan)
        population = sum(len(s.rows) if s.rows else api.native.columns[api.native.aliases[s.column]]['count']
                         for s in q.selections)
        out['aggregate_rows'] = population if q.operation in {'count', 'sum', 'mean', 'distinct', 'count_distinct'} else 0
        out['comparison_rows'] = population / 2 if q.operation == 'compare' else 0
        out['projection_rows'] = population if q.group_by or q.operation in {'distinct', 'count_distinct'} else 0
        out['materialized_mib'] = sum(
            min(len(s.rows) if s.rows else api.native.columns[api.native.aliases[s.column]]['count'],
                q.limit if q.operation not in {'count', 'sum', 'mean', 'distinct', 'count_distinct'} else 2)
            * api.native.columns[api.native.aliases[s.column]]['average_record_bytes'] / 1048576
            for s in q.selections)
    else:
        n = len(api.vectors.ids)
        profile = profile or retrieval_profile(api, q, api.eligible_vectors(q))
        subset, hits = profile['eligible'], profile['hits']
        fraction = subset / max(1, n)
        out.update(requested_hits=q.limit, eligible_vectors=subset, eligible_fraction=fraction,
                   region_filters=len(q.region_ids), paper_filters=len(q.paper_ids))
        # Expected global prefix size before metadata filtering. Exact FAISS may
        # rescan the Flat index while doubling its prefix; ties can add more work.
        prefix = min(n, max(2 * q.limit, q.limit + 1))
        expected = min(n, hits / max(fraction, 1 / max(1, n)))
        passes = 0 if not subset else 1
        if not plan.startswith('P05'):
            while prefix < expected:
                prefix = min(n, prefix * 2)
                passes += 1
        dimension = api.vectors.vectors.shape[1] / 1e6
        out['metadata_rows'] = n
        out['subset_dimensions'] = subset * dimension if plan.startswith('P05') else 0
        out['vector_dimensions'] = (subset if plan.startswith('P05') else n) * dimension * passes
        out['search_passes'] = passes
        out['witnesses'] = hits + profile['chart_facts']
        out['source_mib'] = profile['source_bytes'] / 1048576
        out['entity_mib'] = profile['parents_bytes'] / 1048576
        if q.kind == 'hybrid':
            out['join_regions'] = profile['join_regions']
            out['join_rows'] = profile['join_measurements']
            if plan.endswith('SCAN'):
                out['scanned'] = api.store.stats['kinds']['measurement']
                out['entity_mib'] += out['scanned'] * api.native.mean_record_bytes['measurement'] / 1048576
            else:
                out['posted'] = profile['join_postings']
                out['entity_mib'] += profile['join_posting_bytes'] / 1048576
            out['witnesses'] += profile['join_measurements']
            out['materialized_mib'] = profile['join_measurement_bytes'] / 1048576
    return out


def vector(api, q, plan):
    w = work(api, q, plan)
    return np.asarray([w[f] for f in FEATURES], dtype=float)


def analytical_score(w):
    """Preserve the transparent unfitted work baseline for comparisons."""
    return (1 + w['scanned'] + w['posted'] + .8 * w['covered']
            + 100 * w['subset_dimensions'] + 50 * w['vector_dimensions']
            + w['witnesses'] + w['attribute_probes'] + w['attribute_build_rows'])


def estimate(api, q, plan, *, features=None):
    w = features if features is not None else work(api, q, plan)
    if api.cost_model:
        from evidence_planner.revamp.cost_regression import predict

        base = predict(api.cost_model, [w[f] for f in FEATURES])
        calibration = api.cost_model.get('idle_calibration')
        if calibration:
            gap = max(0, perf_counter() - getattr(api, '_last_operator_finished', perf_counter()))
            fraction = min(1, max(0, (gap - calibration['active_seconds']) /
                                  (calibration['idle_seconds'] - calibration['active_seconds'])))
            base *= 1 + fraction * (calibration['route_factors'].get(plan, 1) - 1)
        return base
    return analytical_score(w)


def path(api):
    return api.root / "artifacts/revamp/native-cost-models" / (identity(api) + ".json")


def load(api):
    p = path(api)
    if not p.exists():
        return None
    result = json.loads(p.read_text())
    return result if result["identity"] == identity(api) and result["features"] == list(FEATURES) else None


def workload(api):
    cases = []
    columns = [
        (a, api.native.columns[g])
        for a, g in api.native.aliases.items()
        if api.native.columns[g]["datatype"] == "number" and api.native.columns[g]["ordered"]
    ]
    # Deterministic systematic source sampling, independent of QA questions or answers.
    for i, pos in enumerate(np.linspace(0, len(columns) - 1, 36, dtype=int)):
        alias, g = columns[pos]
        op = ("max", "lookup", "count")[i % 3]
        if op == 'max' and g['excluded_counts']['ineligible']:
            op = 'lookup'
        if api.native.extraction.get(g["region_id"].removeprefix("region:"), {}).get("status") in {
            "partial",
            "quarantined",
        }:
            op = "lookup"
        rows = (
            [
                api.native.row_alias[
                    next(
                        rid
                        for rid, oid in g["rows"].items()
                        if oid in api.native.facts
                        and api.native.facts[oid]["data"]["value"]["kind"] == "printed"
                    )
                ]
            ]
            if i % 4 == 1
            else []
        )
        step = Step(
            label="operator probe",
            operation=op,
            selections=[Selection(column=alias, rows=rows)],
            direction="higher",
            limit=1 if op == "max" else 5,
            lower="",
            upper="",
            lower_inclusive=True,
            upper_inclusive=True,
            count_mode="numeric",
            group_by=[],
            distinct_field="value",
            conditions=[],
        )
        # Split independently of the three-operation cycle. The old i%3 split
        # accidentally put every MAX in validation and no MAX in calibration.
        cases.append(("validation" if i % 5 == 0 else "calibration", step, None))
    for i, pid in enumerate([None, *list(api.papers)[:3]]):
        for kind in ("semantic", "hybrid"):
            for limit in (2, 8):
                q = RetrievalQuery(
                    question="operator probe",
                    kind=kind,
                    paper_ids=(pid,) if pid else (),
                    labels=("passage",) if kind == "hybrid" else (),
                    operation="evidence",
                    limit=limit,
                    retrieval_purpose="explanation",
                )
                cases.append(
                    ("validation" if (i + int(kind == "hybrid") + int(limit == 8)) % 3 == 0 else "calibration",
                     q, (i * 7 + limit) % len(api.vectors.ids))
                )
    # Attribute joins need their own calibration terms; never fit those new
    # coefficients using a workload containing only unfiltered operators.
    pairs = set()
    for aid, states in getattr(api.native, "attribute_states", {}).items():
        for row, state in states.items():
            if state is not True:
                continue
            for gid in api.native.row_columns[row]:
                group = api.native.columns[gid]
                oid = group["rows"][row]
                if oid in api.native.facts and api.native.facts[oid]["data"]["value"]["kind"] == "printed":
                    pairs.add((aid, gid))
    candidates = sorted(pairs)
    if candidates:
        for i, pos in enumerate(np.linspace(0, len(candidates)-1, min(8, len(candidates)), dtype=int)):
            aid, gid = candidates[pos]
            step = Step(label="stored attribute join probe", operation="lookup",
                        selections=[Selection(column=api.native.column_alias[gid], rows=[])], direction="higher", limit=2,
                        lower="", upper="", lower_inclusive=True, upper_inclusive=True, count_mode="numeric",
                        group_by=[], distinct_field="value", conditions=[],
                        attribute_filters=[AttributeFilter(attribute_id=aid, state="present")])
            cases.append(("validation" if i % 4 == 0 else "calibration", step, None))
    return cases


def calibrate(api, repetitions=3):
    api.cost_model = None
    start_identity = identity(api)
    cases = workload(api)
    frozen = [
        {"split": split, "type": type(q).__name__, "query": q.model_dump(), "vector": pos}
        for split, q, pos in cases
    ]
    p = path(api)
    if p.stem != start_identity:
        raise RuntimeError("Operator implementation changed before measurement started")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_name(p.stem + "-workload.json").write_text(json.dumps(frozen, indent=2) + "\n")
    measured = []
    rng = np.random.default_rng(510)
    for split, q, pos in cases:
        vec = api.vectors.vectors[pos] if pos is not None else None
        plans = [plan for plan in api.plans(q) if plan["eligible"]]
        samples = {plan["id"]: [] for plan in plans}
        signature = None
        for _ in range(repetitions):
            for plan in rng.permutation(plans):
                result = api.execute(q, plan["id"], vec)
                if signature is not None and result["signature"] != signature:
                    raise ValueError("Physical plans disagree during cost calibration")
                signature = result["signature"]
                samples[plan["id"]].append(result["observed_ms"])
        measured.append(
            {
                "split": split,
                "plans": [
                    {
                        "id": plan["id"],
                        "features": vector(api, q, plan["id"]).tolist(),
                        "samples_ms": samples[plan["id"]],
                        "median_ms": median(samples[plan["id"]]),
                    }
                    for plan in plans
                ],
            }
        )
    training = [p for r in measured if r["split"] == "calibration" for p in r["plans"]]
    x, y = np.asarray([p["features"] for p in training]), np.asarray([p["median_ms"] for p in training])
    scales = np.maximum(x.max(axis=0), 1)
    # Preserve a positive measured setup floor for each route rather than allowing
    # a zero coefficient to imply free execution. Fit the remaining costs on
    # calibration cases only; validation cannot change these floors or weights.
    floor = np.zeros(len(FEATURES))
    for route in ROUTES:
        samples = [p["median_ms"] for p in training if p["id"] == route]
        if samples:
            floor[FEATURES.index(route)] = 0.1 * min(samples)
    target = np.maximum(0, y - x @ floor)
    residual, _ = nnls(np.vstack([x / scales, np.eye(len(FEATURES)) * 1e-7]), np.r_[target, np.zeros(len(FEATURES))])
    w = residual / scales + floor
    validation = []
    routes = Counter()
    for row in (r for r in measured if r["split"] == "validation"):
        chosen = min(row["plans"], key=lambda p: np.asarray(p["features"]) @ w)
        fastest = min(row["plans"], key=lambda p: p["median_ms"])
        routes[chosen["id"]] += 1
        prediction = float(np.asarray(chosen["features"]) @ w)
        validation.append(
            {
                "chosen": chosen["id"],
                "fastest": fastest["id"],
                "chosen_ms": chosen["median_ms"],
                "fastest_ms": fastest["median_ms"],
                "regret_ratio": chosen["median_ms"] / fastest["median_ms"],
                "predicted_ms": prediction,
                "prediction_absolute_error_ms": abs(prediction - chosen["median_ms"]),
                "prediction_ratio_error": max(prediction / chosen["median_ms"], chosen["median_ms"] / prediction),
            }
        )
    report = {
        "identity": start_identity,
        "generation_id": api.descriptor["generation_id"],
        "features": FEATURES,
        "weights": w.tolist(),
        "setup_floors_ms": {r: float(floor[FEATURES.index(r)]) for r in ROUTES},
        "status": "measured_native_v1",
        "repetitions": repetitions,
        "calibration_queries": len(training) and sum(r["split"] == "calibration" for r in measured),
        "validation_queries": len(validation),
        "routes": dict(routes),
        "validation": validation,
        "within_20_percent": sum(v["regret_ratio"] <= 1.2 for v in validation),
        "median_regret_ratio": median(v["regret_ratio"] for v in validation),
        "median_prediction_ratio_error": median(v["prediction_ratio_error"] for v in validation),
        "median_prediction_absolute_error_ms": median(v["prediction_absolute_error_ms"] for v in validation),
        "qualification": "Warm operator/source timings; separate from QA accuracy and model latency. No route quotas.",
    }
    p.with_name(p.stem + "-measurements.json").write_text(json.dumps(measured, indent=2) + "\n")
    if identity(api) != start_identity:
        raise RuntimeError("Runtime/environment changed during measurement; raw samples retained, model not activated")
    p.write_text(json.dumps(report, indent=2) + "\n")
    api.cost_model = report
    return report
