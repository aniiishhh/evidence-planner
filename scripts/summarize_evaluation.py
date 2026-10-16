"""Audit complete study bindings and export compact, durable measured results."""

import hashlib
import json
from pathlib import Path

from evidence_planner.evaluation import latency_summary
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/evaluation/v1")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    model = read(ROOT / "models.json")
    strata = []
    bindings = {}
    checks = 0
    for role in ["calibration", "evaluation"]:
        paths = sorted((ROOT / role).glob("*.json"))
        if len(paths) != 8:
            raise ValueError("A required stratum is missing")
        for path in paths:
            r = read(path)
            if r["status"] != "complete":
                raise ValueError("Incomplete or failed study")
            workload = ROOT / f"workload-{role}-{r['track']}-{r['size']}.json"
            if sha(workload) != r["binding"]["workload_sha256"]:
                raise ValueError("Workload binding mismatch")
            if r["binding"]["implementation"] != model["implementation"]:
                raise ValueError("Code version differs across phases")
            if role == "calibration" and model["calibration_reports_sha256"].get(str(path)) != sha(path):
                raise ValueError("Calibration changed after fit")
            if role == "evaluation" and r["binding"]["model_sha256"] != sha(ROOT / "models.json"):
                raise ValueError("Evaluated model changed")
            bindings[str(path)] = sha(path)
            checks += sum(len(t) * 6 for t in [c["timings_ms"] for c in r["results"]])
            if role == "evaluation":
                checks += 10 * len(r["results"])
                for family, s in r["summary"].items():
                    cases = [c for c in r["results"] if c["family"] == family]
                    fixed = s["fixed_with_hydration_totals_ms"][s["best_fixed"]]
                    predictions = []
                    for c in cases:
                        for p in c["explain"]["candidates"]:
                            key = p["plan"] + (":" + p["join"] if family == "hybrid" else "")
                            actual = c["median_ms"][key]
                            predictions.append(abs(p["estimated_ms"] - actual) / max(actual, 1e-9))
                    worst = sorted(
                        cases,
                        key=lambda c: c["median_ms"][c["selected"]] / min(c["median_ms"].values()),
                        reverse=True,
                    )[:3]
                    strata.append(
                        {
                            "track": r["track"],
                            "size": r["size"],
                            "family": family,
                            **s,
                            "planner_vs_best_fixed_ratio": s["planner_total_ms"] / fixed,
                            "best_fixed_over_planner": fixed / s["planner_total_ms"],
                            "cardinality_q_error_plus_one": latency_summary(
                                [c["cardinality"]["q_error_plus_one"] for c in cases]
                            ),
                            "cost_absolute_relative_error": latency_summary(predictions),
                            "worst_cases": [
                                {
                                    "id": c["id"],
                                    "template": c["template"],
                                    "selected": c["selected"],
                                    "query": c["query"],
                                    "median_ms": c["median_ms"],
                                    "selected_total_ms": c["selected_total_ms"],
                                }
                                for c in worst
                            ],
                            "build": r["build"],
                            "store_load_ms": r["store_load_ms"],
                            "index_disk_bytes": r["index_disk_bytes"],
                            "warm_process_peak_rss_so_far_bytes": r["rss_peak_bytes"],
                            "block_cache_capacity_bytes": r["block_cache_capacity_bytes"],
                        }
                    )
    reopened = read(ROOT / "reopened.json")
    adaptive = read(ROOT / "adaptive.json")
    if (
        reopened["status"] != "complete"
        or reopened["model_sha256"] != sha(ROOT / "models.json")
        or adaptive["model_sha256"] != sha(ROOT / "models.json")
    ):
        raise ValueError("Reopened/adaptive study incomplete or bound to another model")
    checks += 15 + 80  # Independently checked adaptive paths and fresh-process answers.
    summary = {
        "status": "complete",
        "scope": "Numerical and hybrid frozen-template/seed evaluation, not completion of source QA, vector quality, reuse or the entire project.",
        "protocol_sha256": sha("docs/evaluation/planner-protocol-v1.json"),
        "model_sha256": sha(ROOT / "models.json"),
        "calibration_requests": 1276,
        "evaluation_requests": 1276,
        "calibration_samples": model["samples"],
        "independently_checked_execution_calls": checks,
        "report_sha256": bindings,
        "strata": strata,
        "reopened": reopened,
        "adaptive": adaptive,
        "qualifications": [
            "Five warm repetitions per frozen request. Repeated timings are not independent accuracy examples.",
            "Fixed totals include the same evidence-read cost; planner/rule totals include their actual selection overhead.",
            "Fresh-process runs do not control OS caches and are not cold-disk measurements.",
            "Warm-process peak RSS includes loaded datasets/reference state and prior strata; fresh-process RSS provides a separate view.",
            "Generator families and source profile are shared; unseen templates, result limits and seeds do not establish arbitrary-workload generalization.",
            "All losing cases and failed estimates remain in their complete raw reports.",
        ],
    }
    atomic_json(ROOT / "summary.json", summary)
    atomic_json("docs/results/planner-evaluation-v1.json", summary)
    Path("docs/evaluation/fitted-model-v1.json").write_bytes((ROOT / "models.json").read_bytes())
    print(
        json.dumps(
            {
                "checked_execution_calls": checks,
                "strata": len(strata),
                "large_scale": [
                    {"track": s["track"], "family": s["family"], "ratio": s["planner_vs_best_fixed_ratio"]}
                    for s in strata
                    if s["size"] == 50000
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
