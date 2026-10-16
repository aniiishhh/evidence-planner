"""Frozen reuse lifecycle, weighted rollup and stale-generation evaluation."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import resource
import statistics
from pathlib import Path
from time import perf_counter

from evaluate_planner import hydrate

from evidence_planner.datasets import load_dataset
from evidence_planner.engine import UnifiedPlanner
from evidence_planner.evaluation import SQLReference, check_execution, latency_summary
from evidence_planner.executor import execute
from evidence_planner.hybrid import HybridQuery, PredicateTable
from evidence_planner.models import PLANS, Query
from evidence_planner.planner import FEATURES, CostModel, choose
from evidence_planner.reuse import available, key, materialize, materialize_rollup, populate_cache
from evidence_planner.reuse_planner import ReuseCosts, ReusePlanner
from evidence_planner.storage import Store
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/evaluation/reuse-v1")
PROTOCOL = Path("docs/evaluation/reuse-protocol-v1.json")
BASE = Path("artifacts/evaluation/v1/models.json")
SOURCES = [
    "scripts/evaluate_reuse.py",
    "scripts/evaluate_planner.py",
    "src/evidence_planner/reuse.py",
    "src/evidence_planner/reuse_planner.py",
    "src/evidence_planner/engine.py",
    "src/evidence_planner/planner.py",
    "src/evidence_planner/executor.py",
    "src/evidence_planner/models.py",
    "src/evidence_planner/storage.py",
    "src/evidence_planner/evaluation.py",
    "src/evidence_planner/hybrid.py",
]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def implementation():
    return {p: sha(p) for p in SOURCES}


def base_planner():
    model = read(BASE)
    return UnifiedPlanner(
        numerical=CostModel([model["numeric"][f] for f in FEATURES]), hybrid_report=model["hybrid"]
    )


def reset_reuse(store, *, summary=True, cache=True):
    for enabled, kind, plan in [(summary, "summary", "P11"), (cache, "query-cache", "P12")]:
        if enabled:
            for target, _ in list(store.scan((kind + "/").encode())):
                del store.db[target]
            if store.db.get(f"meta/reuse/{plan}".encode()) is not None:
                del store.db[f"meta/reuse/{plan}".encode()]
            store.reuse_kinds.discard(plan)


def checked(store, query, plan, reference):
    started = perf_counter()
    result = execute(store, query, plan).model_dump()
    wall = (perf_counter() - started) * 1000
    check_execution(result, reference.answer(query), query)
    if query.operation == "aggregate" and query.aggregate in ("min", "max"):
        witness = reference.answer(
            query.model_copy(
                update={
                    "operation": "topk",
                    "direction": "lower" if query.aggregate == "min" else "higher",
                    "k": 1,
                }
            )
        )
        if result["witness_ids"] != witness:
            raise ValueError("Independent SQL extremum witness disagreement")
    hydration, _ = hydrate(store, result)
    return result, wall, hydration


def measure(store, request, state, reference, protocol, planner):
    q = Query.model_validate(request["query"])
    expected = reference.answer(q)
    plans = [p for p in protocol["candidates"] if p in PLANS and PLANS[p].supports(q)]
    plans += [p for p in ("P11", "P12") if available(store, q, p)]
    rng = random.Random(protocol["order_seed"] + int(request["id"], 16) + sum(map(ord, state)))
    timings, hydration, examples = {p: [] for p in plans}, {p: [] for p in plans}, {}
    for i in range(protocol["warmups"] + protocol["repetitions"]):
        for p in rng.sample(plans, len(plans)):
            result, wall, h = checked(store, q, p, reference)
            examples[p] = result
            if i >= protocol["warmups"]:
                timings[p].append(wall)
                hydration[p].append(h)
    row = {
        **request,
        "state": state,
        "timings_ms": timings,
        "hydration_ms": hydration,
        "median_ms": {p: statistics.median(v) for p, v in timings.items()},
        "median_total_ms": {
            p: statistics.median(a + b for a, b in zip(v, hydration[p])) for p, v in timings.items()
        },
        "actual_work": {p: v["work"] for p, v in examples.items()},
        "checked_executions": len(plans) * (protocol["warmups"] + protocol["repetitions"]),
    }
    if planner:
        totals, planning = [], []
        for _ in range(protocol["repetitions"]):
            started = perf_counter()
            run = planner.run(q, store=store)
            hydrate(store, run["execution"])
            totals.append((perf_counter() - started) * 1000)
            planning.append(run["explain"]["planning_ms"])
            check_execution(run["execution"], expected, q)
        row.update(
            selected=run["explain"]["selected"],
            explain=run["explain"],
            total_ms=latency_summary(totals),
            total_raw_ms=totals,
            planning_ms=latency_summary(planning),
        )
        row["checked_executions"] += protocol["repetitions"]
    return row


def population(store, requests, base):
    aggregate = Query.model_validate(
        next(r["query"] for r in requests if r["query"]["operation"] == "aggregate")
    )
    started = perf_counter()
    summary = materialize(store, aggregate)
    wall = (perf_counter() - started) * 1000
    return {
        "summary_wall_ms": wall,
        "summary_internal_ms": summary["population_ms"],
        "summary_work": summary["population_work"],
        "summary_payload_bytes": len(store.db[key(store, aggregate, "summary")]),
    }


def populate_queries(store, requests, base, reference):
    populations = {}
    for request in requests:
        q = Query.model_validate(request["query"])
        started = perf_counter()
        explain = choose(store, q, base.numerical)
        fresh = min(
            (c for c in explain["candidates"] if c["plan"] in PLANS), key=lambda c: c["estimated_ms"]
        )["plan"]
        result = execute(store, q, fresh)
        populate_cache(store, q, result)
        total = (perf_counter() - started) * 1000
        check_execution(result.model_dump(), reference.answer(q), q)
        populations[request["id"]] = {
            "cache_wall_ms": total,
            "fresh_plan": fresh,
            "fresh_internal_ms": result.elapsed_ms,
            "planning_ms": explain["planning_ms"],
            "payload_bytes": len(store.db[key(store, q, "query-cache")]),
        }
    return populations


def rollup_study(store_path, rows, entities, request, reference, protocol):
    # Independent fixture: values unchanged, unequal fictional agent-kind groups.
    import copy

    related = copy.deepcopy(entities)
    kinds = {}
    for config in related["method_configuration"]:
        bucket = int(hashlib.sha256(config["id"].encode()).hexdigest(), 16) % 10
        kinds[config["id"]] = "machine" if bucket < 6 else "human" if bucket < 9 else "unknown"
        config["agent_kind"] = kinds[config["id"]]
    modified = [r.model_copy(update={"agent_kind": kinds[r.configuration_id]}) for r in rows]
    if not store_path.exists():
        Store.build(store_path, modified, related)
    independent = SQLReference(modified, related)
    parent = Query.model_validate(request["query"])
    parent = parent.model_copy(
        update={"filters": {f: v for f, v in parent.filters.items() if f != "agent_kind"}}
    )
    try:
        with Store(store_path) as store:
            reset_reuse(store)
            children = [
                parent.model_copy(update={"filters": {**parent.filters, "agent_kind": v}})
                for v in sorted(store.stats[store.group(parent)]["counts"]["agent_kind"])
            ]
            started = perf_counter()
            parts = [materialize(store, q) for q in children]
            child_wall = (perf_counter() - started) * 1000
            started = perf_counter()
            result = materialize_rollup(store, parent, children=children)
            rollup_wall = (perf_counter() - started) * 1000
            checks = []
            for agg in ("count", "sum", "mean", "min", "max"):
                q = parent.model_copy(update={"aggregate": agg})
                r, wall, h = checked(store, q, "P11", independent)
                checks.append({"aggregate": agg, "value": r["value"], "wall_ms": wall, "hydration_ms": h})
            return {
                "qualification": "Separate hash-partition simulation; no prevalence claim or change to lifecycle data.",
                "manifest": json.loads(store.db[b"meta/manifest"]),
                "partitions": [p["statistics"] for p in parts],
                "parent": parent.model_dump(),
                "statistics": result["statistics"],
                "child_build_wall_ms": child_wall,
                "rollup_wall_ms": rollup_wall,
                "rollup_work": result["population_work"],
                "checks": checks,
                "naive_average_of_group_means": statistics.mean(
                    p["statistics"]["mean"] for p in parts if p["statistics"]["count"]
                )
                if result["statistics"]["count"]
                else None,
            }
    finally:
        independent.close()


def maintenance(store, requests, rows, entities, reference, directory, base):
    tests = []
    aggregate = Query.model_validate(
        next(r["query"] for r in requests if r["query"]["operation"] == "aggregate")
    )
    top = Query.model_validate(next(r["query"] for r in requests if r["query"]["operation"] == "topk"))
    variants = {
        "conflict_policy": aggregate.model_copy(update={"include_conflicts": True}),
        "uncovered_filter": aggregate.model_copy(
            update={"filters": {**aggregate.filters, "origin": "reuse-missing-origin"}}
        ),
        "different_k": top.model_copy(update={"k": top.k + 1}),
        "different_direction": top.model_copy(update={"direction": "lower"}),
    }
    for name, query in variants.items():
        if available(store, query, "P11") or available(store, query, "P12"):
            raise ValueError("A changed policy unexpectedly matched a reuse entry")
        checked(store, query, "P04", reference)
        tests.append({"test": name, "hit": False, "fallback_sql_checked": True})
    source_row = next(
        r
        for r in rows
        if r.comparison_scope == aggregate.comparison_scope and r.metric_id == aggregate.metric_id
    )
    reporting = aggregate.model_copy(
        update={"comparison_scope": None, "reporting_group": source_row.reporting_group}
    )
    if (
        key(store, reporting, "summary") == key(store, aggregate, "summary")
        or available(store, reporting, "P11")
        or available(store, reporting, "P12")
    ):
        raise ValueError("Reporting scope inherited a comparison-scope result")
    tests.append({"test": "reporting_vs_comparison", "hit": False})

    changed = [
        r.model_copy(
            update={
                "value": r.value + 1,
                "raw_value": str(r.value + 1),
                "raw_unit": r.unit,
                "normalization_factor": "1",
                "printed_decimal_places": len(str(r.value + 1).partition(".")[2]),
            }
        )
        for r in rows
    ]
    changed_path = directory / "changed-generation"
    if not changed_path.exists():
        Store.build(changed_path, changed, entities)
    copied = [(k, v) for kind in (b"summary/", b"query-cache/") for k, v in store.scan(kind)]
    changed_reference = SQLReference(changed, entities)
    try:
        with Store(changed_path) as other:
            for target, raw in copied:
                other.db[target] = raw
            for p in ("P11", "P12"):
                other.db[f"meta/reuse/{p}".encode()] = b"true"
                other.reuse_kinds.add(p)
            for q in (aggregate, top):
                if available(other, q, "P11") or available(other, q, "P12"):
                    raise ValueError("Old bytes leaked across corpus generations")
                checked(other, q, "P04", changed_reference)
            tests.append(
                {
                    "test": "changed_generation_with_old_bytes_present",
                    "copied_entries": len(copied),
                    "hit": False,
                    "fallback_sql_checked": True,
                    "manifest": json.loads(other.db[b"meta/manifest"]),
                }
            )
    finally:
        changed_reference.close()
    policies = []
    for decision in ("true", "false"):
        path = directory / f"policy-{decision}.json"
        if path.exists():
            table = PredicateTable(path)
            table.attach(store)
        else:
            table = PredicateTable.build(
                store,
                path,
                predicate_id="reuse-semantic-test",
                generation=f"reuse-policy-{decision}",
                decisions={c["id"]: decision for c in entities["method_configuration"]},
                provenance="Controlled policy-change fixture, not factual model labels",
            )
        query = HybridQuery(
            numerical=top, predicate_id=table.predicate_id, policy_generation=table.generation
        )
        reference.db.execute("update labels set decision=?", (1 if decision == "true" else 0,))
        run = base.run(query, store=store, predicates=table)
        check_execution(run["execution"], reference.answer(top, hybrid=True), top, hybrid=True)
        if any(c["plan"] in ("P11", "P12") for c in run["explain"]["candidates"]):
            raise ValueError("Numeric cache consumed by changed semantic policy")
        policies.append(
            {
                "decision": decision,
                "generation": table.generation,
                "returned": len(run["execution"]["ids"]),
                "candidates": [c["plan"] for c in run["explain"]["candidates"]],
            }
        )
    try:
        base.explain(
            query.model_copy(update={"policy_generation": "reuse-policy-true"}), store=store, predicates=table
        )
    except ValueError:
        tests.append({"test": "semantic_policy_generation_mismatch", "rejected": True})
    else:
        raise ValueError("Mismatched semantic generation accepted")
    tests.append({"test": "semantic_policy_change_never_reuses_numeric_cache", "policies": policies})
    return tests


def run_stratum(spec, protocol, costs=None):
    name = f"{spec['track']}-{spec['size']}"
    destination = ROOT / spec["role"] / f"{name}.json"
    destination.parent.mkdir(exist_ok=True)
    if sha(spec["dataset"]) != spec["dataset_sha256"]:
        raise ValueError("Frozen dataset changed")
    binding = {
        "implementation": implementation(),
        "protocol_sha256": sha(PROTOCOL),
        "workloads_sha256": sha(ROOT / "workloads.json"),
        "base_model_sha256": sha(BASE),
        "model_sha256": sha(ROOT / "model.json") if costs else None,
    }
    state = (
        read(destination)
        if destination.exists()
        else {
            "status": "running",
            "binding": binding,
            "role": spec["role"],
            "track": spec["track"],
            "size": spec["size"],
            "groups": [],
        }
    )
    if state["binding"] != binding:
        raise ValueError("Frozen run binding changed; preserve the previous version")
    if state["status"] == "complete":
        print(json.dumps({"stratum": name, "role": spec["role"], "reused_complete": True}), flush=True)
        return
    rows, entities = load_dataset(spec["dataset"])
    reference = SQLReference(rows, entities)
    directory = Path(spec["index"])
    started = perf_counter()
    if not directory.exists():
        Store.build(directory, rows, entities)
        atomic_json(directory / "build.json", {"build_wall_ms": (perf_counter() - started) * 1000})
    started = perf_counter()
    store = Store(directory)
    state["store_load_ms"] = (perf_counter() - started) * 1000
    state["build"] = read(directory / "build.json")
    state["manifest"] = json.loads(store.db[b"meta/manifest"])
    if state["manifest"] != read(spec["input_workload"])["manifest"]:
        raise ValueError("Private reuse index differs from the frozen dataset generation")
    state["versions"] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{p: importlib.metadata.version(p) for p in ("rocksdict", "numpy", "scipy")},
    }
    base = base_planner()
    planner = ReusePlanner.from_base(base, costs) if costs else None
    done = {g["scope"] for g in state["groups"]}
    groups = list(spec["groups"].items())
    random.Random(protocol["order_seed"]).shuffle(groups)
    try:
        for scope, requests in groups:
            if scope in done:
                continue
            requests = list(requests)
            random.Random(protocol["order_seed"] + sum(map(ord, scope))).shuffle(requests)
            reset_reuse(store)
            measured = []
            populations = {}
            for regime in protocol["states"]:
                if regime == "summary_only":
                    populations.update(population(store, requests, base))
                elif regime == "cache_only":
                    reset_reuse(store, cache=False)
                    populations["cache"] = populate_queries(store, requests, base, reference)
                elif regime == "both":
                    started = perf_counter()
                    aggregate = Query.model_validate(
                        next(r["query"] for r in requests if r["query"]["operation"] == "aggregate")
                    )
                    materialize(store, aggregate)
                    populations["both_summary_rebuild_wall_ms"] = (perf_counter() - started) * 1000
                for request in requests:
                    measured.append(measure(store, request, regime, reference, protocol, planner))
            state["groups"].append({"scope": scope, "population": populations, "results": measured})
            state["rss_peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            atomic_json(destination, state)
            print(
                json.dumps(
                    {
                        "stratum": name,
                        "role": spec["role"],
                        "groups": len(state["groups"]),
                        "total": len(groups),
                    }
                ),
                flush=True,
            )
        last_requests = spec["groups"][state["groups"][-1]["scope"]]
        # A resumed completed group can have a different key state after interruption.
        reset_reuse(store)
        population(store, last_requests, base)
        reset_reuse(store, cache=False)
        populate_queries(store, last_requests, base, reference)
        population(store, last_requests, base)
        state["maintenance"] = maintenance(store, last_requests, rows, entities, reference, directory, base)
        rollup_request = next(r for r in last_requests if r["query"]["operation"] == "aggregate")
        state["rollup"] = rollup_study(
            directory / "rollup-fixture", rows, entities, rollup_request, reference, protocol
        )
        state["index_disk_bytes_including_maintenance_fixtures"] = sum(
            p.stat().st_size for p in directory.rglob("*") if p.is_file()
        )
        store.close()
        store = None
        started = perf_counter()
        with Store(directory) as reopened:
            state["reopen_handle_ms"] = (perf_counter() - started) * 1000
            state["reopen_hits"] = []
            for request in last_requests:
                q = Query.model_validate(request["query"])
                for plan in ("P11", "P12"):
                    if available(reopened, q, plan):
                        checked(reopened, q, plan, reference)
                        state["reopen_hits"].append({"id": request["id"], "plan": plan})
        if implementation() != binding["implementation"]:
            raise ValueError("Implementation changed during execution")
        state["status"] = "complete"
        atomic_json(destination, state)
    except Exception as error:
        state["status"] = "failed"
        state["failure"] = {"type": type(error).__name__, "message": str(error)}
        atomic_json(destination, state)
        raise
    finally:
        if store is not None:
            store.close()
        reference.close()


def fit():
    samples, hashes = [], {}
    for path in sorted((ROOT / "calibration").glob("*.json")):
        report = read(path)
        if report["status"] != "complete" or report["binding"]["implementation"] != implementation():
            raise ValueError("Calibration incomplete or changed")
        hashes[str(path)] = sha(path)
        for group in report["groups"]:
            for case in group["results"]:
                for plan in ("P11", "P12"):
                    if plan in case["median_ms"]:
                        samples.append(
                            {
                                "plan": plan,
                                "payload_bytes": case["actual_work"][plan]["bytes_read"],
                                "elapsed_ms": case["median_ms"][plan],
                            }
                        )
    if len(hashes) != 4:
        raise ValueError("Missing calibration strata")
    costs = ReuseCosts.fit(samples)
    model = {
        "implementation": implementation(),
        "protocol_sha256": sha(PROTOCOL),
        "workloads_sha256": sha(ROOT / "workloads.json"),
        "base_model_sha256": sha(BASE),
        "calibration_sha256": hashes,
        "feature_names": ReuseCosts.features,
        "coefficients": costs.as_dict(),
        "samples": len(samples),
    }
    target = ROOT / "model.json"
    if target.exists() and read(target) != json.loads(json.dumps(model)):
        raise ValueError("Fitted model is frozen")
    atomic_json(target, model)
    atomic_json("docs/evaluation/reuse-fitted-model-v1.json", {**model, "model_sha256": sha(target)})
    print(json.dumps({"samples": len(samples), "coefficients": costs.as_dict()}), flush=True)


def amortization(build, fresh, hit, horizons):
    saving = fresh - hit
    return {
        "build_wall_ms": build,
        "fresh_ms": fresh,
        "hit_ms": hit,
        "break_even_hits": math.floor(build / saving) + 1 if saving > 0 else None,
        "horizons": {
            str(h): {"build_plus_hits_ms": build + h * hit, "fresh_executions_ms": h * fresh}
            for h in horizons
        },
    }


def summarize(protocol):
    summary = {
        "status": "complete",
        "protocol_sha256": sha(PROTOCOL),
        "model_sha256": sha(ROOT / "model.json"),
        "implementation": implementation(),
        "strata": [],
    }
    model = read(ROOT / "model.json")
    for path in sorted((ROOT / "evaluation").glob("*.json")):
        report = read(path)
        if (
            report["status"] != "complete"
            or report["binding"]["model_sha256"] != sha(ROOT / "model.json")
            or report["binding"]["implementation"] != implementation()
        ):
            raise ValueError("Evaluation incomplete or changed")
        strata = {
            "track": report["track"],
            "size": report["size"],
            "report_sha256": sha(path),
            "states": {},
            "amortization": [],
            "maintenance": report["maintenance"],
            "rollup": report["rollup"],
            "reopen_hits": len(report["reopen_hits"]),
            "reopen_handle_ms": report["reopen_handle_ms"],
            "build": report["build"],
            "store_load_ms": report["store_load_ms"],
            "index_disk_bytes_including_maintenance_fixtures": report[
                "index_disk_bytes_including_maintenance_fixtures"
            ],
            "rss_peak_bytes": report["rss_peak_bytes"],
        }
        all_cases = [c for g in report["groups"] for c in g["results"]]
        strata["checked_lifecycle_executions"] = sum(c["checked_executions"] for c in all_cases)
        for regime in protocol["states"]:
            cases = [c for c in all_cases if c["state"] == regime]
            chosen, fastest, errors, regrets = {}, {}, [], []
            fixed = set.intersection(*(set(c["median_total_ms"]) for c in cases))
            totals = {p: sum(c["median_total_ms"][p] for c in cases) for p in fixed}
            for c in cases:
                p = c["selected"]
                best = min(c["median_total_ms"], key=c["median_total_ms"].get)
                chosen[p] = chosen.get(p, 0) + 1
                fastest[best] = fastest.get(best, 0) + 1
                regrets.append(c["median_total_ms"][p] / max(min(c["median_total_ms"].values()), 1e-9))
                for candidate in c["explain"]["candidates"]:
                    actual = c["median_ms"][candidate["plan"]]
                    errors.append(abs(candidate["estimated_ms"] - actual) / max(actual, 1e-9))
            strata["states"][regime] = {
                "requests": len(cases),
                "chosen": chosen,
                "fastest": fastest,
                "execution_regret": latency_summary(regrets),
                "within_10_percent": sum(r <= 1.1 for r in regrets),
                "cost_relative_error": latency_summary(errors),
                "planner_total_ms": sum(c["total_ms"]["median"] for c in cases),
                "planning_total_ms": sum(c["planning_ms"]["median"] for c in cases),
                "fixed_totals_ms": totals,
                "best_fixed": min(totals, key=totals.get),
            }
        for group in report["groups"]:
            cold = {c["id"]: c for c in group["results"] if c["state"] == "cold"}
            for c in group["results"]:
                for plan in ("P11", "P12"):
                    if plan not in c["median_total_ms"]:
                        continue
                    fresh = min(cold[c["id"]]["median_total_ms"].values())
                    build = (
                        group["population"]["summary_wall_ms"]
                        if plan == "P11"
                        else group["population"]["cache"][c["id"]]["cache_wall_ms"]
                    )
                    operator = amortization(build, fresh, c["median_total_ms"][plan], protocol["horizons"])
                    planner_inclusive = amortization(
                        build,
                        cold[c["id"]]["total_ms"]["median"],
                        c["total_ms"]["median"],
                        protocol["horizons"],
                    )
                    strata["amortization"].append(
                        {
                            "id": c["id"],
                            "state": c["state"],
                            "plan": plan,
                            "operator": operator,
                            "planner_inclusive": planner_inclusive,
                        }
                    )
        summary["strata"].append(strata)
    if len(summary["strata"]) != 4 or any(
        sha(path) != digest for path, digest in model["calibration_sha256"].items()
    ):
        raise ValueError("Missing strata or changed calibration")
    summary["qualification"] = (
        "Warm local replay. Main population/amortization uses wall time including writes; rollup fixture is a separate labeled partition simulation. Planner-inclusive amortization follows the actually selected route, which can bypass reuse. Source accuracy and arbitrary semantic caching are outside this study."
    )
    atomic_json(ROOT / "summary.json", summary)
    atomic_json("docs/results/reuse-evaluation-v1.json", summary)
    print(
        json.dumps(
            {
                "strata": [
                    {
                        "track": s["track"],
                        "size": s["size"],
                        "choices": {k: v["chosen"] for k, v in s["states"].items()},
                    }
                    for s in summary["strata"]
                ]
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["calibration", "fit", "evaluation", "summary"])
    args = parser.parse_args()
    protocol = read(PROTOCOL)
    workloads = read(ROOT / "workloads.json")
    if workloads["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("Frozen protocol changed")
    if args.phase == "fit":
        fit()
    elif args.phase == "summary":
        summarize(protocol)
    else:
        costs = None
        if args.phase == "evaluation":
            model = read(ROOT / "model.json")
            if (
                model["implementation"] != implementation()
                or model["base_model_sha256"] != sha(BASE)
                or model["protocol_sha256"] != sha(PROTOCOL)
                or model["workloads_sha256"] != sha(ROOT / "workloads.json")
            ):
                raise ValueError("Frozen fitted implementation/base model changed")
            costs = ReuseCosts(model["coefficients"])
        for spec in workloads["strata"]:
            if spec["role"] == args.phase:
                run_stratum(spec, protocol, costs)


if __name__ == "__main__":
    main()
