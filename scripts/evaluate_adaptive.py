"""Measured controlled adaptation, with retained work and an independent oracle."""

import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

from evidence_planner.datasets import load_dataset
from evidence_planner.evaluation import SQLReference, check_execution, latency_summary
from evidence_planner.executor import execute
from evidence_planner.models import Query
from evidence_planner.planner import FEATURES, CostModel, choose, estimate
from evidence_planner.storage import Store
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/evaluation/v1")


def main():
    protocol = json.loads(Path("docs/evaluation/adaptive-protocol-v1.json").read_text())
    workload = json.loads((ROOT / "workload-evaluation-controlled-50000.json").read_text())
    model = json.loads((ROOT / "models.json").read_text())
    q = Query(
        comparison_scope=protocol["scope"],
        metric_id=protocol["metric"],
        k=protocol["k"],
        filters=protocol["filters"],
        direction=protocol["direction"],
    )
    rows, entities = load_dataset(workload["dataset"])
    oracle = SQLReference(rows, entities)
    try:
        expected = oracle.answer(q)
        with Store(workload["index"]) as store:
            cost = CostModel([model["numeric"][f] for f in FEATURES])
            stale = choose(store, q, cost, correlated=False)
            budget = max(32, 2 * estimate(store, q, "P03", correlated=False).scanned)
            rng = random.Random(protocol["plan_order_seed"])
            runs = {p: [] for p in protocol["candidates"]}
            for _ in range(protocol["repetitions"]):
                for key in rng.sample(protocol["candidates"], len(protocol["candidates"])):
                    start = perf_counter()
                    result = execute(
                        store,
                        q,
                        "P02" if key == "P02" else "P03",
                        adaptive_budget=budget if key == "P03-adaptive" else None,
                    ).model_dump()
                    total_ms = (perf_counter() - start) * 1000
                    check_execution(result, expected, q)
                    runs[key].append({"total_ms": total_ms, **result})
            report = {
                "protocol": protocol,
                "model_sha256": hashlib.sha256((ROOT / "models.json").read_bytes()).hexdigest(),
                "stale_explain": stale,
                "budget": budget,
                "query": q.model_dump(),
                "runs": runs,
                "summary": {
                    p: latency_summary([r["total_ms"] for r in values]) for p, values in runs.items()
                },
                "qualification": "Forced stale ordered start, not a claim that the cost planner selected the ordered path. All sunk work and transition setup remain in total elapsed time. Warm-local experiment, not cold storage.",
            }
            atomic_json(ROOT / "adaptive.json", report)
            print(
                json.dumps(
                    {
                        "budget": budget,
                        "stale_planner_selected": stale["selected"],
                        "summaries": report["summary"],
                        "switches": [r["work"]["switches"] for r in runs["P03-adaptive"]],
                    }
                ),
                flush=True,
            )
    finally:
        oracle.close()


if __name__ == "__main__":
    main()
