"""Resumable frozen numerical/hybrid calibration and held-out execution study."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import resource
import statistics
import sys
from pathlib import Path
from time import perf_counter

from evidence_planner.engine import UnifiedPlanner
from evidence_planner.evaluation import (
    SQLReference,
    check_execution,
    fit_hybrid,
    latency_summary,
    stratum_summary,
)
from evidence_planner.executor import execute, select_posting
from evidence_planner.hybrid import HybridQuery, PredicateTable, hybrid_execute
from evidence_planner.models import PLANS, Query
from evidence_planner.planner import FEATURES, CostModel, cardinality
from evidence_planner.storage import Store, dumps, prefix, segment
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/evaluation/v1")
PROTOCOL = Path("docs/evaluation/planner-protocol-v1.json")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def workloads(role, protocol):
    paths = [
        ROOT / f"workload-{role}-{track}-{size}.json"
        for track in protocol["data_tracks"]
        for size in protocol["observation_counts"]
    ]
    if any(not p.exists() for p in paths):
        raise ValueError("Freeze every protocol workload before starting measurements")
    return paths


def implementation():
    files = [
        "scripts/evaluate_planner.py",
        "src/evidence_planner/evaluation.py",
        "src/evidence_planner/executor.py",
        "src/evidence_planner/planner.py",
        "src/evidence_planner/engine.py",
        "src/evidence_planner/hybrid.py",
        "src/evidence_planner/models.py",
        "src/evidence_planner/storage.py",
    ]
    return {f: sha(f) for f in files}


def hydrate(store, execution):
    start = perf_counter()
    returned = 0
    for oid in execution.get("ids") or execution.get("witness_ids", []):
        row = json.loads(store.get(oid))
        cfg = json.loads(
            store.db[prefix("entity", "method_configuration") + segment(row["configuration_id"])]
        )
        json.loads(store.db[prefix("entity", "evidence") + segment(row["evidence_id"])])
        json.loads(store.db[prefix("entity", "method") + segment(cfg["method_id"])])
        returned += 1
    return (perf_counter() - start) * 1000, returned


def run_path(store, policy, q, family, key):
    started = perf_counter()
    if family == "numerical":
        result = execute(store, q, key).model_dump()
    else:
        plan, join = key.split(":")
        result = hybrid_execute(store, q, policy, plan, join=join)
    result["operator_elapsed_ms"] = result["elapsed_ms"]
    result["elapsed_ms"] = (perf_counter() - started) * 1000
    return result


def rule_choice(store, q, family):
    p = select_posting(store, q)
    stats = store.stats[store.group(q)]
    count = stats["n"] if p is None else stats["counts"][p[0]].get(p[1], 0)
    selective = count < 0.1 * stats["n"]
    return (
        ("P02" if selective else "P04")
        if family == "numerical"
        else ("P09:index_nested_loop" if selective else "P10:index_nested_loop")
    )


def run_stratum(workload_path, protocol, code, model=None):
    workload = read(workload_path)
    if workload["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("Protocol changed after request freeze")
    if workload["dataset_sha256"] != sha(workload["dataset"]):
        raise ValueError("Frozen dataset changed")
    role = workload["role"]
    folder = ROOT / role
    folder.mkdir(exist_ok=True)
    target = folder / f"{workload['track']}-{workload['size']}.json"
    binding = {
        "workload_sha256": sha(workload_path),
        "implementation": code,
        "model_sha256": sha(ROOT / "models.json") if model else None,
        "policy_sha256": sha(Path(workload["index"]) / "predicates.json"),
    }
    if target.exists():
        old = read(target)
        if old["binding"] != binding:
            raise ValueError("Existing run binding differs; preserve it and use a new run protocol")
        if old["status"] == "complete":
            return old
    raw = read(workload["dataset"])
    from evidence_planner.models import Observation

    rows = [Observation.model_validate(r) for r in raw["observations"]]
    oracle = SQLReference(rows, raw["entities"])
    start = perf_counter()
    store = Store(workload["index"])
    load_ms = (perf_counter() - start) * 1000
    if json.loads(store.db[b"meta/manifest"]) != workload["manifest"]:
        raise ValueError("Frozen index changed")
    if store.reuse_kinds:
        raise ValueError("This workload excludes warmed materializations/query caches")
    policy = PredicateTable(Path(workload["index"]) / "predicates.json")
    for cfg in raw["entities"]["method_configuration"]:
        truth = cfg["semantic_truth"]["hierarchical"]
        expected_decision = "unknown" if truth is None else "true" if truth else "false"
        entry = policy.entries.get(cfg["id"], {})
        if (
            entry.get("decision") != expected_decision
            or entry.get("configuration_sha256") != hashlib.sha256(dumps(cfg)).hexdigest()
        ):
            raise ValueError("Frozen policy disagrees with generator configuration truth")
    planner = (
        UnifiedPlanner(
            numerical=CostModel([model["numeric"][f] for f in FEATURES]), hybrid_report=model["hybrid"]
        )
        if model
        else None
    )
    state = {
        "status": "running",
        "binding": binding,
        "role": role,
        "track": workload["track"],
        "size": workload["size"],
        "store_load_ms": load_ms,
        "build": read(Path(workload["index"]) / "build.json"),
        "index_disk_bytes": sum(p.stat().st_size for p in Path(workload["index"]).rglob("*") if p.is_file()),
        "results": [],
        "platform": platform.platform(),
        "timing_regime": "warm-local; OS cache residency not controlled",
        "rss_peak_bytes": 0,
        "package_versions": {
            p: importlib.metadata.version(p) for p in ("numpy", "scipy", "rocksdict", "pydantic")
        },
        "python": sys.version,
        "block_cache_capacity_bytes": store.db.property_int_value("rocksdb.block-cache-capacity"),
    }
    if target.exists():
        state = read(target)
    completed = {c["id"] for c in state["results"]}
    try:
        for request in workload["requests"]:
            if request["id"] in completed:
                continue
            rng = random.Random(protocol["plan_order_seed"] + workload["size"] + int(request["id"], 16))
            q = Query.model_validate(request["query"])
            family = request["family"]
            typed = (
                q
                if family == "numerical"
                else HybridQuery(
                    numerical=q, predicate_id=policy.predicate_id, policy_generation=policy.generation
                )
            )
            plans = (
                [p for p in protocol["numeric_candidates"] if PLANS[p].supports(q)]
                if family == "numerical"
                else list(protocol["hybrid_candidates"])
            )
            expected = oracle.answer(q, hybrid=family == "hybrid")
            for _ in range(protocol["warmups"]):
                for key in rng.sample(plans, len(plans)):
                    result = run_path(store, policy, typed, family, key)
                    check_execution(result, expected, q, hybrid=family == "hybrid")
            timings = {p: [] for p in plans}
            examples = {}
            for _ in range(protocol["repetitions"]):
                for key in rng.sample(plans, len(plans)):
                    result = run_path(store, policy, typed, family, key)
                    check_execution(result, expected, q, hybrid=family == "hybrid")
                    timings[key].append(result["elapsed_ms"])
                    examples[key] = result
            case = {
                **request,
                "timings_ms": timings,
                "median_ms": {p: statistics.median(t) for p, t in timings.items()},
                "actual_work": {p: r["work"] for p, r in examples.items()},
                "expected": expected,
            }
            if planner:
                planned = []
                planning = []
                hydration = []
                rules = []
                selected = []
                for _ in range(protocol["repetitions"]):
                    begun = perf_counter()
                    run = planner.run(typed, store=store, predicates=policy)
                    evidence_ms, count = hydrate(store, run["execution"])
                    planned.append((perf_counter() - begun) * 1000)
                    planning.append(run["explain"]["planning_ms"])
                    hydration.append(evidence_ms)
                    check_execution(run["execution"], expected, q, hybrid=family == "hybrid")
                    key = run["explain"]["selected"] + (
                        ":" + run["explain"]["selected_join"] if family == "hybrid" else ""
                    )
                    selected.append(key)
                    begun = perf_counter()
                    rule = rule_choice(store, q, family)
                    rule_result = run_path(store, policy, typed, family, rule)
                    hydrate(store, rule_result)
                    rules.append((perf_counter() - begun) * 1000)
                    check_execution(rule_result, expected, q, hybrid=family == "hybrid")
                if len(set(selected)) != 1:
                    raise RuntimeError("Immutable query selected inconsistent plans")
                case.update(
                    selected=selected[0],
                    explain=run["explain"],
                    selected_total_ms=latency_summary(planned),
                    planning_ms=latency_summary(planning),
                    hydration_ms=latency_summary(hydration),
                    rule=rule,
                    rule_total_ms=latency_summary(rules),
                    hydrated_records=count,
                    selected_total_raw_ms=planned,
                    planning_raw_ms=planning,
                    hydration_raw_ms=hydration,
                    rule_total_raw_ms=rules,
                )
                estimated = cardinality(store, q)[1]
                eligible = oracle.answer(
                    q.model_copy(update={"operation": "aggregate", "aggregate": "count"})
                )
                case["cardinality"] = {
                    "population": "numeric metadata matches before the semantic policy",
                    "estimated": estimated,
                    "actual": eligible,
                    "absolute_error": abs(estimated - eligible),
                    "q_error_plus_one": max(
                        (estimated + 1) / (eligible + 1), (eligible + 1) / (estimated + 1)
                    ),
                }
            state["results"].append(case)
            state["rss_peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024
            )
            atomic_json(target, state)
            if len(state["results"]) % 25 == 0:
                print(
                    json.dumps(
                        {
                            "role": role,
                            "track": workload["track"],
                            "size": workload["size"],
                            "completed": len(state["results"]),
                            "requests": len(workload["requests"]),
                        }
                    ),
                    flush=True,
                )
        if implementation() != code:
            raise RuntimeError("Evaluation implementation changed during run")
        state["status"] = "complete"
        if planner:
            state["summary"] = {
                family: stratum_summary([c for c in state["results"] if c["family"] == family])
                for family in ["numerical", "hybrid"]
            }
        atomic_json(target, state)
        print(json.dumps({"complete": str(target), "queries": len(state["results"])}), flush=True)
        return state
    except Exception as e:
        state.update(status="failed", error_type=type(e).__name__)
        atomic_json(target, state)
        raise
    finally:
        store.close()
        oracle.close()


def fit(code, protocol):
    numerical = []
    hybrid = []
    files = {}
    for path in sorted((ROOT / "calibration").glob("*.json")):
        report = read(path)
        if (
            report["status"] != "complete"
            or report["role"] != "calibration"
            or report["binding"]["implementation"] != code
        ):
            raise ValueError("Invalid calibration report")
        files[str(path)] = sha(path)
        for case in report["results"]:
            for plan, timing in case["median_ms"].items():
                sample = {
                    "plan": plan,
                    "elapsed_ms": timing,
                    "work": case["actual_work"][plan],
                    "k": case["query"]["k"],
                }
                (numerical if case["family"] == "numerical" else hybrid).append(sample)
    if len(files) != len(protocol["data_tracks"]) * len(protocol["observation_counts"]):
        raise ValueError("Every calibration stratum must complete before fitting")
    model = {
        "numeric": CostModel.fit(numerical).as_dict(),
        "hybrid": fit_hybrid(hybrid),
        "calibration_reports_sha256": files,
        "protocol_sha256": sha(PROTOCOL),
        "implementation": code,
        "samples": {"numerical": len(numerical), "hybrid": len(hybrid)},
        "qualification": "Fit exclusively on the protocol calibration templates, seeds and datasets; evaluation timings never enter fitting.",
    }
    target = ROOT / "models.json"
    if target.exists() and dumps(read(target)) != dumps(model):
        raise ValueError("Fitted models are frozen; use a new run version")
    atomic_json(target, model)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["calibration", "fit", "evaluation", "all"], default="all")
    args = parser.parse_args()
    protocol = read(PROTOCOL)
    code = implementation()
    if args.phase in ["calibration", "all"]:
        for path in workloads("calibration", protocol):
            run_stratum(path, protocol, code)
    if args.phase in ["fit", "all"]:
        fit(code, protocol)
    if args.phase in ["evaluation", "all"]:
        model = read(ROOT / "models.json")
        if model["implementation"] != code or model["protocol_sha256"] != sha(PROTOCOL):
            raise ValueError("Frozen model binding mismatch")
        for path in workloads("evaluation", protocol):
            run_stratum(path, protocol, code, model)


if __name__ == "__main__":
    main()
