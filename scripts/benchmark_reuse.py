"""Isolate reuse state in a copied, closed immutable corpus generation."""

import json
import shutil
import statistics
from pathlib import Path

from evidence_planner.executor import execute
from evidence_planner.models import Query
from evidence_planner.reuse import materialize, populate_cache
from evidence_planner.storage import Store


def main():
    source = Path("data/indexes/mock-v2-911")
    target = Path("data/indexes/mock-reuse-v2-911")
    if not target.exists():
        # All source-build/benchmark writers must be closed before this command.
        with Store(source):
            shutil.copytree(source, target)
    results = []
    with Store(target) as store:
        for group in range(5):
            q = Query(
                metric_id="success",
                comparison_scope=f"mock-{group}",
                operation="aggregate",
                aggregate="mean",
                filters={"modality": "vision"},
            )
            from evidence_planner.reuse import available, key

            if available(store, q, "P11"):
                build = json.loads(store.db[key(store, q, "summary")])
            else:
                build = materialize(store, q)
            original = execute(store, q, "P04")
            if not available(store, q, "P12"):
                populate_cache(store, q, original)
            timings = {}
            for p in ("P02", "P04", "P11", "P12"):
                runs = [execute(store, q, p) for _ in range(15)]
                assert all(r.value == original.value for r in runs)
                timings[p] = statistics.median(r.elapsed_ms for r in runs)
            saving = min(timings["P02"], timings["P04"]) - timings["P11"]
            results.append(
                {
                    "query": q.model_dump(),
                    "summary_build_ms": build["population_ms"],
                    "summary_build_work": build["population_work"],
                    "median_ms": timings,
                    "summary_break_even_lookups": int(build["population_ms"] / saving) + 1
                    if saving > 0
                    else None,
                }
            )
    report = {
        "rows": 50000,
        "results": results,
        "repetitions": 15,
        "qualification": "Warm local replay. Summary construction cost and empirical amortization included. "
        "Corpus/policy digest keys isolate generations; immutable source data require rebuild on updates.",
    }
    Path("artifacts/reuse-benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "queries": len(results),
                "summary_break_even_lookups": [r["summary_break_even_lookups"] for r in results],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
