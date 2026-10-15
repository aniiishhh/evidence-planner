"""Build 50K hierarchies and run measured, independently checked crossovers.

Development uses seed 510; evaluation uses seed 911. Both seeds share declared
workload families: this is a development demonstration, not final M9 evaluation.
"""

import json
import platform
import random
import sqlite3
import statistics
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from evidence_planner.datasets import save_dataset, synthetic
from evidence_planner.executor import execute
from evidence_planner.models import PLANS, Query
from evidence_planner.planner import CostModel, choose, estimate
from evidence_planner.storage import Store


def workload():
    queries = []
    for scope in range(5):
        for k in (3, 10, 50):
            for direction in ("higher", "lower"):
                queries.append(
                    Query(
                        metric_id="success",
                        comparison_scope=f"mock-{scope}",
                        k=k,
                        direction=direction,
                        filters={"modality": "vision", "agent_kind": "machine"},
                    )
                )
        for agg in ("mean", "count"):
            queries.append(
                Query(
                    metric_id="latency",
                    comparison_scope=f"mock-{scope}",
                    operation="aggregate",
                    aggregate=agg,
                    filters={"modality": "vision"},
                )
            )
    return queries


def reference(rows, q, db):
    where = "scope=? AND metric=?"
    values = [q.comparison_scope, q.metric_id]
    if not q.include_conflicts:
        where += " AND conflict=0"
    # Only fixed known field names enter SQL; values are always bound.
    for f, v in q.filters.items():
        where += f" AND {f}=?"
        values.append(v)
    if q.operation == "topk":
        order = "DESC" if q.direction == "higher" else "ASC"
        return [
            r[0]
            for r in db.execute(
                f"SELECT id FROM facts WHERE {where} ORDER BY value {order}, id ASC LIMIT ?", (*values, q.k)
            )
        ]
    operation = {"mean": "AVG", "count": "COUNT", "sum": "SUM", "min": "MIN", "max": "MAX"}[q.aggregate]
    return db.execute(f"SELECT {operation}(value) FROM facts WHERE {where}", values).fetchone()[0]


def sqlite_reference(rows):
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE facts (id TEXT,scope TEXT,metric TEXT,value REAL,conflict INT,modality TEXT,agent_kind TEXT)"
    )
    db.executemany(
        "INSERT INTO facts VALUES(?,?,?,?,?,?,?)",
        [
            (r.id, r.comparison_scope, r.metric_id, r.value, r.conflict, r.modality, r.agent_kind)
            for r in rows
        ],
    )
    return db


def check(result, expected, q):
    if q.operation == "topk":
        assert result.ids == expected, (result.plan, q, result.ids, expected)
    else:
        import math

        assert result.value == expected or math.isclose(result.value, expected, abs_tol=1e-8)


def main():
    outdir = Path("artifacts/planner")
    outdir.mkdir(parents=True, exist_ok=True)
    samples = []
    build_info = []
    for seed, role in ((510, "calibration"), (911, "evaluation")):
        rows, entities = synthetic(seed)
        db_path = Path(f"data/indexes/mock-v2-{seed}")
        start = perf_counter()
        if not db_path.exists():
            Store.build(db_path, rows, entities)
            save_dataset(f"data/generated/mock-v2-{seed}.json", rows, entities)
            build_info.append(
                {
                    "seed": seed,
                    "build_ms": (perf_counter() - start) * 1000,
                    "bytes": sum(p.stat().st_size for p in db_path.rglob("*") if p.is_file()),
                }
            )
        ref = sqlite_reference(rows)
        with Store(db_path) as store:
            if role == "calibration":
                # Warm once; randomize plan order and use measured medians.
                rng = random.Random(510)
                for q in workload():
                    plans = [p for p in PLANS if q.operation in PLANS[p].operations]
                    rng.shuffle(plans)
                    for p in plans:
                        execute(store, q, p)
                        runs = [execute(store, q, p) for _ in range(3)]
                        expected = reference(rows, q, ref)
                        for r in runs:
                            check(r, expected, q)
                        r = runs[0]
                        samples.append(
                            {
                                "plan": p,
                                "k": q.k,
                                "query": q.model_dump(),
                                "elapsed_ms": statistics.median(x.elapsed_ms for x in runs),
                                "work": r.work.model_dump(),
                            }
                        )
                model = CostModel.fit(samples)
                (outdir / "cost-model.json").write_text(
                    json.dumps({"weights_ms": model.as_dict(), "samples": samples}, indent=2) + "\n"
                )
                print(
                    json.dumps({"calibration_samples": len(samples), "coefficients": model.as_dict()}),
                    flush=True,
                )
            else:
                rng = random.Random(911)
                results = []
                for qi, q in enumerate(workload()):
                    explanation = choose(store, q, model)
                    expected = reference(rows, q, ref)
                    timings = {}
                    actual = {}
                    plans = [p for p in PLANS if q.operation in PLANS[p].operations]
                    for _ in range(5):
                        rng.shuffle(plans)
                        for p in plans:
                            r = execute(store, q, p)
                            check(r, expected, q)
                            timings.setdefault(p, []).append(r.elapsed_ms)
                            actual[p] = r.model_dump()
                    medians = {p: statistics.median(v) for p, v in timings.items()}
                    oracle = min(medians, key=medians.get)
                    # Independent selected executions include actual planning overhead.
                    selected_runs = []
                    planning_times = []
                    for _ in range(5):
                        st = perf_counter()
                        ex = choose(store, q, model)
                        planning_times.append(ex["planning_ms"])
                        r = execute(store, q, ex["selected"])
                        selected_runs.append((perf_counter() - st) * 1000)
                        check(r, expected, q)
                    p02_rows = estimate(store, q, "P02").scanned
                    rule = "P02" if p02_rows < store.stats[store.group(q)]["n"] * 0.1 else "P04"
                    results.append(
                        {
                            "id": qi,
                            "query": q.model_dump(),
                            "explain": explanation,
                            "actual": actual,
                            "raw_timings_ms": timings,
                            "median_ms": medians,
                            "planner_total_ms": statistics.median(selected_runs),
                            "planning_median_ms": statistics.median(planning_times),
                            "rule": rule,
                            "oracle": oracle,
                            "regret_ms": medians[explanation["selected"]] - medians[oracle],
                        }
                    )
                # Controlled stale-correlation experiment: begin with global-independence estimate.
                aq = Query(
                    metric_id="success", comparison_scope="mock-1", k=10, filters={"modality": "vision"}
                )
                stale = choose(store, aq, model, correlated=False)
                budget = max(32, 2 * estimate(store, aq, "P03", correlated=False).scanned)
                adaptive = execute(store, aq, "P03", adaptive_budget=budget)
                check(adaptive, reference(rows, aq, ref), aq)
                static = execute(store, aq, "P03")
                eligible_common = set.intersection(*(set(r["median_ms"]) for r in results))
                fixed = {p: sum(r["median_ms"][p] for r in results) for p in sorted(eligible_common)}
                best_fixed = min(fixed, key=fixed.get)
                totals = {
                    "fixed_ms": fixed,
                    "best_fixed": best_fixed,
                    "planner_with_planning_ms": sum(r["planner_total_ms"] for r in results),
                    "rule_ms": sum(r["median_ms"][r["rule"]] for r in results),
                    "oracle_execution_ms": sum(min(r["median_ms"].values()) for r in results),
                    "chosen_plan_counts": {
                        p: sum(r["explain"]["selected"] == p for r in results) for p in PLANS
                    },
                    "oracle_plan_counts": {p: sum(r["oracle"] == p for r in results) for p in PLANS},
                }
                report = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "platform": platform.platform(),
                    "rows": len(rows),
                    "calibration_seed": 510,
                    "evaluation_seed": 911,
                    "cache_regime": "warm RocksDB/OS caches, single local process; not a disk-I/O scalability claim",
                    "qualification": "Controlled synthetic development crossover demonstration; equal weight per query; final M9 held-out evaluation pending.",
                    "queries_checked": len(results),
                    "repetitions": 5,
                    "totals": totals,
                    "builds": build_info,
                    "adaptive": {
                        "stale_explain": stale,
                        "budget": budget,
                        "qualification": "Controlled stale-correlation start, then observed-prefix budget triggers posting fallback.",
                        "static_ordered": static.model_dump(),
                        "switched": adaptive.model_dump(),
                    },
                    "results": results,
                }
                (outdir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
                print(
                    json.dumps(
                        {
                            "queries_checked": len(results),
                            "totals": totals,
                            "adaptive_switches": adaptive.work.switches,
                        },
                        indent=2,
                    ),
                    flush=True,
                )
        ref.close()


if __name__ == "__main__":
    main()
