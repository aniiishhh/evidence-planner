"""Measured semantic/numerical order and join choices on frozen generator labels."""

import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from evidence_planner.datasets import synthetic
from evidence_planner.hybrid import HybridQuery, PredicateTable, hybrid_execute
from evidence_planner.models import Query
from evidence_planner.planner import cardinality
from evidence_planner.storage import Store


def features(w, k):
    return np.asarray(
        [1, w["scanned"], w["postings"], w["semantic_decisions"], w["sorted_rows"] * math.log2(k + 1)]
    )


def queries():
    for scope in range(5):
        for k in (3, 10, 30):
            for direction in ("higher", "lower"):
                yield Query(
                    metric_id="success",
                    comparison_scope=f"mock-{scope}",
                    filters={"modality": "vision"},
                    direction=direction,
                    k=k,
                )


def reference(rows, entities, q):
    truths = {r["id"]: r["semantic_truth"]["hierarchical"] for r in entities["method_configuration"]}
    eligible = [
        r
        for r in rows
        if r.comparison_scope == q.comparison_scope
        and r.metric_id == q.metric_id
        and not r.conflict
        and r.modality == "vision"
        and truths[r.configuration_id]
    ]
    ordered = sorted(eligible, key=lambda r: ((-1 if q.direction == "higher" else 1) * r.value, r.id))
    seen, result = set(), []
    for r in ordered:
        if r.configuration_id not in seen:
            result.append(r.id)
            seen.add(r.configuration_id)
        if len(result) == q.k:
            break
    return result


def estimate(store, q, table, plan, join):
    stats = store.stats[store.group(q)]
    cfg_ids = stats["counts"]["configuration_id"]
    sem_p = sum(table.entries[c]["decision"] == "true" for c in cfg_ids) / max(1, len(cfg_ids))
    fanout = stats["n"] / max(1, len(cfg_ids))
    n, eligible, _, posting_n = cardinality(store, q)
    if plan == "P09":
        return {
            "scanned": posting_n,
            "postings": posting_n,
            "semantic_decisions": len(cfg_ids)
            if join == "hash_semijoin"
            else min(len(cfg_ids), math.ceil(eligible / fanout)),
            "sorted_rows": math.ceil(eligible * sem_p / fanout),
        }
    demand = math.ceil(q.k / max(0.001, sem_p) * fanout)
    inflated = q.model_copy(update={"k": demand})
    _, _, prefix_n, _ = cardinality(store, inflated)
    return {
        "scanned": prefix_n,
        "postings": 0,
        "semantic_decisions": len(cfg_ids)
        if join == "hash_semijoin"
        else min(len(cfg_ids), math.ceil(q.k / max(0.001, sem_p))),
        "sorted_rows": 0,
    }


def main():
    samples, results = [], []
    weights = None
    options = [(p, j) for p in ("P09", "P10") for j in ("index_nested_loop", "hash_semijoin")]
    for seed in (510, 911):
        rows, entities = synthetic(seed)
        with Store(f"data/indexes/mock-v2-{seed}") as store:
            path = Path(f"data/cache/predicates/mock-{seed}-hierarchy-v2.json")
            table = (
                PredicateTable(path)
                if path.exists()
                else PredicateTable.build(
                    store,
                    path,
                    predicate_id="hierarchical",
                    generation=f"mock-{seed}-v2",
                    decisions={
                        r["id"]: "true" if r["semantic_truth"]["hierarchical"] else "false"
                        for r in entities["method_configuration"]
                    },
                    provenance="generator_truth; frozen local predicate replay, no live inference timing",
                )
            )
            table.attach(store)
            for qi, q in enumerate(queries()):
                hq = HybridQuery(numerical=q, predicate_id="hierarchical", policy_generation=table.generation)
                expected = reference(rows, entities, q)
                answers = {}
                for plan, join in options:
                    runs = [hybrid_execute(store, hq, table, plan, join=join) for _ in range(3)]
                    for r in runs:
                        assert r["ids"] == expected, (plan, join, q, r["ids"], expected)
                    r = dict(runs[0], median_ms=statistics.median(x["elapsed_ms"] for x in runs))
                    answers[f"{plan}-{join}"] = r
                    if seed == 510:
                        samples.append({"features": features(r["work"], q.k).tolist(), "ms": r["median_ms"]})
                if seed == 911:
                    if weights is None:
                        raise RuntimeError("Calibration must precede evaluation")
                    predictions = {
                        f"{p}-{j}": float(features(estimate(store, q, table, p, j), q.k) @ weights)
                        for p, j in options
                    }
                    selected = min(predictions, key=predictions.get)
                    results.append(
                        {
                            "id": qi,
                            "query": hq.model_dump(),
                            "selected": selected,
                            "estimated_ms": predictions,
                            "answers": answers,
                        }
                    )
            if seed == 510:
                x = np.asarray([s["features"] for s in samples])
                scale = np.maximum(np.linalg.norm(x, axis=0), 1e-9)
                coeff, _ = nnls(x / scale, np.asarray([s["ms"] for s in samples]))
                weights = coeff / scale
    report = {
        "feature_names": [
            "setup",
            "fetch_scans",
            "postings",
            "distinct_configuration_decisions",
            "topk_work",
        ],
        "weights_ms": weights.tolist(),
        "calibration_seed": 510,
        "evaluation_seed": 911,
        "choices": {name: sum(r["selected"] == name for r in results) for name in results[0]["answers"]},
        "qualification": "Controlled development experiment over generator labels; local semantic-cache joins measured, no invented model latency. "
        "Distinct configurations ranked by their best qualifying source claim; full model/extraction accuracy separate.",
        "results": results,
    }
    Path("artifacts/hybrid-benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"queries": len(results), "choices": report["choices"]}, indent=2))


if __name__ == "__main__":
    main()
