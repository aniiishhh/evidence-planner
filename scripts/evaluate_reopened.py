"""Fresh-process observations; explicitly not a cold-disk benchmark."""

import argparse
import hashlib
import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from evidence_planner.engine import UnifiedPlanner
from evidence_planner.evaluation import check_execution, latency_summary
from evidence_planner.hybrid import HybridQuery, PredicateTable
from evidence_planner.models import Query
from evidence_planner.planner import FEATURES, CostModel
from evidence_planner.storage import Store, prefix, segment
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/evaluation/v1")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker(workload, query_id):
    w = read(workload)
    model = read(ROOT / "models.json")
    report = read(ROOT / "evaluation" / f"{w['track']}-{w['size']}.json")
    if (
        report["status"] != "complete"
        or report["binding"]["workload_sha256"] != sha(workload)
        or report["binding"]["model_sha256"] != sha(ROOT / "models.json")
    ):
        raise ValueError("Warm reference binding mismatch")
    case = next(c for c in report["results"] if c["id"] == query_id)
    q = Query.model_validate(case["query"])
    started = perf_counter()
    store = Store(w["index"])
    try:
        policy = PredicateTable(Path(w["index"]) / "predicates.json")
        planner = UnifiedPlanner(
            numerical=CostModel([model["numeric"][f] for f in FEATURES]), hybrid_report=model["hybrid"]
        )
        typed = (
            q
            if case["family"] == "numerical"
            else HybridQuery(
                numerical=q, predicate_id=policy.predicate_id, policy_generation=policy.generation
            )
        )
        load_ms = (perf_counter() - started) * 1000
        begun = perf_counter()
        run = planner.run(typed, store=store, predicates=policy)
        hydration = perf_counter()
        for oid in run["execution"].get("ids") or run["execution"].get("witness_ids", []):
            row = json.loads(store.get(oid))
            cfg = json.loads(
                store.db[prefix("entity", "method_configuration") + segment(row["configuration_id"])]
            )
            json.loads(store.db[prefix("entity", "evidence") + segment(row["evidence_id"])])
            json.loads(store.db[prefix("entity", "method") + segment(cfg["method_id"])])
        hydration_ms = (perf_counter() - hydration) * 1000
        total_ms = (perf_counter() - begun) * 1000
        check_execution(run["execution"], case["expected"], q, hybrid=case["family"] == "hybrid")
        print(
            json.dumps(
                {
                    "resource_load_ms": load_ms,
                    "selected_total_ms": total_ms,
                    "planning_ms": run["explain"]["planning_ms"],
                    "hydration_ms": hydration_ms,
                    "selected": run["explain"]["selected"],
                    "selected_join": run["explain"].get("selected_join"),
                    "rss_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    * (1 if sys.platform == "darwin" else 1024),
                }
            )
        )
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--query-id")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.query_id)
        return
    protocol = read("docs/evaluation/reopened-protocol-v1.json")
    results = []
    for workload in sorted(ROOT.glob("workload-evaluation-*.json")):
        w = read(workload)
        for family in ["numerical", "hybrid"]:
            query = next(q for q in w["requests"] if q["family"] == family)
            runs = []
            for _ in range(protocol["repetitions"]):
                started = perf_counter()
                child = subprocess.run(
                    [sys.executable, __file__, "--worker", str(workload), "--query-id", query["id"]],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                wall_ms = (perf_counter() - started) * 1000
                r = json.loads(child.stdout)
                r["process_wall_ms"] = wall_ms
                runs.append(r)
            results.append(
                {
                    "role": "evaluation",
                    "track": w["track"],
                    "size": w["size"],
                    "family": family,
                    "request": query,
                    "runs": runs,
                    "summary": {
                        k: latency_summary([r[k] for r in runs])
                        for k in [
                            "resource_load_ms",
                            "selected_total_ms",
                            "planning_ms",
                            "hydration_ms",
                            "process_wall_ms",
                            "rss_peak_bytes",
                        ]
                    },
                }
            )
            atomic_json(
                ROOT / "reopened.json",
                {
                    "protocol": protocol,
                    "worker_sha256": sha(__file__),
                    "model_sha256": sha(ROOT / "models.json"),
                    "status": "complete" if len(results) == 16 else "running",
                    "results": results,
                },
            )
            print(
                json.dumps(
                    {
                        "track": w["track"],
                        "size": w["size"],
                        "family": family,
                        "selected_total_ms": results[-1]["summary"]["selected_total_ms"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
