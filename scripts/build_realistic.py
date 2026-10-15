"""Build and independently check source-informed fictional scale datasets."""

import argparse
import hashlib
import json
import math
import random
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

from evidence_planner.dataset_audit import audit
from evidence_planner.datasets import load_dataset, save_dataset
from evidence_planner.executor import execute
from evidence_planner.hybrid import HybridQuery, PredicateTable, hybrid_execute
from evidence_planner.models import PLANS, Query
from evidence_planner.realistic import fit_profile, generate, nested_subset
from evidence_planner.storage import Store, dumps
from evidence_planner.text_indexing import atomic_json


def verify(store, rows, entities, policy):
    """SQLite is independent of production matches, scans and rank helpers."""
    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "create table claims(id text, scope text, metric text, value real, agent text, modality text, cfg text, conflict int)"
        )
        db.executemany(
            "insert into claims values(?,?,?,?,?,?,?,?)",
            [
                (
                    r.id,
                    r.comparison_scope,
                    r.metric_id,
                    r.value,
                    r.agent_kind,
                    r.modality,
                    r.configuration_id,
                    int(r.conflict),
                )
                for r in rows
            ],
        )
        db.execute("create table labels(cfg text primary key, decision int)")
        db.executemany(
            "insert into labels values(?,?)",
            [(c["id"], c["semantic_truth"]["hierarchical"]) for c in entities["method_configuration"]],
        )
        populations = Counter((r.comparison_scope, r.metric_id) for r in rows)
        ranked = sorted(populations, key=lambda p: (-populations[p], p))
        selected = ranked[:6] + random.Random(20261016).sample(ranked, min(10, len(ranked)))
        outcomes = []
        checks = 0
        for i, (scope, metric) in enumerate(dict.fromkeys(selected)):
            for operation in ["topk", "min", "max", "count", "sum", "mean"]:
                modality = ["vision", "text", None, "unavailable"][i % 4]
                filters = {"agent_kind": "machine", **({"modality": modality} if modality else {})}
                q = Query(
                    comparison_scope=scope,
                    metric_id=metric,
                    k=7,
                    filters=filters,
                    direction="higher" if i % 2 else "lower",
                    operation="topk" if operation == "topk" else "aggregate",
                    aggregate="count" if operation == "topk" else operation,
                )
                where = "scope=? and metric=? and agent=? and conflict=0"
                values = [scope, metric, "machine"]
                if modality:
                    where += " and modality=?"
                    values.append(modality)
                order = "desc" if q.direction == "higher" else "asc"
                if operation == "topk":
                    expected = [
                        x[0]
                        for x in db.execute(
                            f"select id from claims where {where} order by value {order},id limit 7", values
                        )
                    ]
                else:
                    sql_op = {"mean": "avg"}.get(operation, operation)
                    expected = db.execute(
                        f"select {sql_op}(value) from claims where {where}", values
                    ).fetchone()[0]
                    if operation == "sum" and expected is None:
                        expected = 0.0  # Declared engine empty-sum identity.
                answers = {}
                for plan, spec in PLANS.items():
                    if not spec.supports(q):
                        continue
                    r = execute(store, q, plan)
                    actual = r.ids if operation == "topk" else r.value
                    if isinstance(expected, (float, int)):
                        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-7), (
                            plan,
                            q,
                            actual,
                            expected,
                        )
                    else:
                        assert actual == expected, (plan, q, actual, expected)
                    checks += 1
                    answers[plan] = {"scanned": r.work.scanned, "elapsed_ms": r.elapsed_ms}
                outcomes.append({"query": q.model_dump(), "reference": expected, "work": answers})
                if operation == "topk":
                    hybrid = HybridQuery(
                        numerical=q, predicate_id=policy.predicate_id, policy_generation=policy.generation
                    )
                    # Rank every eligible claim first, retaining each config's
                    # best qualifying row. This reference never calls executor helpers.
                    all_rows = db.execute(
                        f"select id,cfg from claims join labels using(cfg) where {where} and decision=1 order by value {order},id",
                        values,
                    ).fetchall()
                    seen = set()
                    expected_hybrid = []
                    for oid, cfg in all_rows:
                        if cfg in seen:
                            continue
                        seen.add(cfg)
                        expected_hybrid.append(oid)
                        if len(expected_hybrid) == 7:
                            break
                    for plan in ["P09", "P10"]:
                        for join in ["index_nested_loop", "hash_semijoin"]:
                            actual = hybrid_execute(store, hybrid, policy, plan, join=join)
                            assert actual["ids"] == expected_hybrid, (plan, join, hybrid)
                            checks += 1
        return {
            "sql_plan_checks": checks,
            "numeric_queries": outcomes,
            "qualification": "Development execution checks, not final held-out timing or semantic model accuracy.",
        }
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--size", type=int, default=50000)
    args = parser.parse_args()
    pub = json.loads(Path("artifacts/automatic-corpus.json").read_text())
    source = Path(f"data/generated/automatic-corpus-{pub['dataset_sha256']}.json")
    real, related = load_dataset(source)
    profile = fit_profile(real, related)
    profile_path = Path(f"data/cache/mock-profiles/{profile['sha256']}.json")
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(profile_path, profile)
    for seed in args.seed or [510, 911]:
        rows, entities = generate(profile, seed=seed, n=args.size)
        digest = hashlib.sha256(dumps([r.model_dump() for r in rows]) + dumps(entities)).hexdigest()[:16]
        target = Path(f"data/indexes/source-shaped-{seed}-{digest}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with tempfile.TemporaryDirectory(prefix="mock-private-", dir=target.parent) as tmp:
                built = Path(tmp) / "index"
                Store.build(built, rows, entities)
                with Store(built) as store:
                    policy = PredicateTable.build(
                        store,
                        built / "predicates.json",
                        predicate_id="hierarchical",
                        generation=digest,
                        decisions={
                            c["id"]: (
                                "unknown"
                                if c["semantic_truth"]["hierarchical"] is None
                                else "true"
                                if c["semantic_truth"]["hierarchical"]
                                else "false"
                            )
                            for c in entities["method_configuration"]
                        },
                        provenance="fictional_generator_truth; unknown when description leaves planning organization unspecified",
                    )
                    verified = verify(store, rows, entities, policy)
                    atomic_json(built / "sql-verification.json", verified)
                built.rename(target)
        else:
            verified = json.loads((target / "sql-verification.json").read_text())
        dataset = Path(f"data/generated/source-shaped-{seed}-{digest}.json")
        save_dataset(dataset, rows, entities)
        scales = []
        for n in [1000, 10000, 25000, 50000]:
            if n > args.size:
                continue
            subset, closure = nested_subset(rows, entities, n)
            path = (
                dataset if n == args.size else Path(f"data/generated/source-shaped-{seed}-{digest}-{n}.json")
            )
            if n != args.size:
                save_dataset(path, subset, closure)
            scales.append(
                {
                    "size": n,
                    "path": str(path),
                    "observations_sha256": hashlib.sha256(
                        dumps([r.model_dump() for r in subset])
                    ).hexdigest(),
                    "audit": audit(subset, closure),
                }
            )
        report = {
            "protocol": profile["protocol"],
            "seed": seed,
            "dataset": str(dataset),
            "index": str(target),
            "profile": str(profile_path),
            "profile_sha256": profile["sha256"],
            "source_dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "profile_source_observations": profile["source_observations"],
            "profile_source_papers": len(profile["source_papers"]),
            "assumptions": profile["assumptions"],
            "audit": audit(rows, entities),
            "scales": scales,
            "sql_plan_checks": verified["sql_plan_checks"],
            "qualification": profile["qualification"],
        }
        atomic_json(f"artifacts/realistic-mock-{seed}.json", report)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "index": str(target),
                    "observations": len(rows),
                    "configurations": len(entities["method_configuration"]),
                    "unique_descriptions": report["audit"]["unique_configuration_descriptions"],
                    "sql_plan_checks": verified["sql_plan_checks"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
