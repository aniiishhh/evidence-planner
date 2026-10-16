"""Freeze, calibrate, and evaluate new operators without touching legacy studies."""

import argparse
import hashlib
import json
import platform
import random
import statistics
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from evidence_planner.analytical_access import ANALYTICAL_PLANS, execute_analytical, generation
from evidence_planner.analytical_contracts import ANALYTICAL_PROTOCOL, AnalyticalQuery
from evidence_planner.analytical_evaluation import AnalyticalReference
from evidence_planner.analytical_planner import AnalyticalCosts, AnalyticalPlanner, implementation
from evidence_planner.analytical_statistics import build_statistics, make_query, validate_statistics
from evidence_planner.readonly_store import ReadOnlyStore
from evidence_planner.storage import prefix
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/evaluation/analytical-v1")
PROTOCOL = Path("docs/evaluation/analytical-protocol-v1.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    automatic = json.loads(Path("artifacts/automatic-corpus.json").read_text())["index"]
    return {
        "controlled-calibration": "data/indexes/evaluation-v1-controlled-20261-50000-groupstats-v1",
        "controlled-evaluation": "data/indexes/evaluation-v1-controlled-20267-50000-groupstats-v1",
        "source_shaped-calibration": "data/indexes/evaluation-v1-source_shaped-20261-50000-groupstats-v1",
        "source_shaped-evaluation": "data/indexes/evaluation-v1-source_shaped-20267-50000-groupstats-v1",
        "automatic": automatic,
        "fixture": "data/indexes/pilot-v2",
        "live-mock": "data/indexes/mock-v2-911",
    }


def queries(store, seed, role):
    rng = random.Random(seed)
    groups = [k for k, s in sorted(store.stats.items()) if s["n"] >= 6 and k.startswith("comparison/")]
    if not groups:
        groups = [k for k, s in sorted(store.stats.items()) if s["n"] >= 3 and k.startswith("reporting/")]
    # Query strata are selected before observing any timing or fitted winner.
    if len(groups) > 6:
        groups = rng.sample(groups, 6)
    result = []
    for key in groups:
        base = make_query(key)
        records = [
            json.loads(raw) for _, raw in store.scan(prefix("cover", *base.scope, base.metric_id, "higher"))
        ]
        ascending = sorted(r["value"] for r in records)
        fractions = (0.12, 0.37, 0.73) if role == "calibration" else (0.19, 0.41, 0.81)
        lo, mid, hi = [ascending[min(len(ascending) - 1, int(f * len(ascending)))] for f in fractions]
        filters = [
            {},
            {"modality": "vision"},
            {"modality": "text", "agent_kind": "machine"},
            {"configuration_id": records[rng.randrange(len(records))]["configuration_id"]},
        ]
        for index, template in enumerate(
            [
                "range-narrow",
                "range-broad",
                "bounded-topk",
                "bounded-count",
                "bounded-mean",
                "bounded-extreme",
                "difference-means",
                "difference-points",
            ]
        ):
            fields = dict(
                base.model_dump(),
                filters=filters[index % 4],
                include_conflicts=False,
                direction=rng.choice(["higher", "lower"]),
                k=rng.choice([2, 8, 24] if role == "calibration" else [5, 17, 41]),
                page_size=rng.choice([3, 11, 31] if role == "calibration" else [5, 17, 37]),
            )
            fields["bounds"] = {
                "lower": lo if index % 2 else mid,
                "upper": hi,
                "lower_inclusive": index % 3 != 0,
                "upper_inclusive": index % 2 == 0,
            }
            fields["operation"] = "range" if index < 2 else "topk" if index == 2 else "aggregate"
            fields["aggregate"] = {3: "count", 4: "mean", 5: "min" if role == "calibration" else "max"}.get(
                index, "count"
            )
            if index >= 6:
                fields.update(operation="difference", bounds=None, filters={})
                if index == 6:
                    fields.update(
                        left={"filters": {"modality": "vision"}, "aggregate": "mean"},
                        right={"filters": {"modality": "text"}, "aggregate": "mean"},
                    )
                else:
                    valid = [r for r in records if not r["conflict"]]
                    fields.update(
                        left={"observation_id": valid[0]["id"]},
                        right={"observation_id": valid[-1]["id"]},
                        difference_mode="absolute" if role == "calibration" else "relative_percent",
                    )
            q = AnalyticalQuery.model_validate(fields)
            result.append({"template": template, "query": q.model_dump()})
    return result


def freeze():
    if (ROOT / "workloads.json").exists():
        raise ValueError("Frozen analytical workloads already exist; do not overwrite them")
    protocol = json.loads(PROTOCOL.read_text())
    tasks, sidecars = [], {}
    for name, path in sources().items():
        with ReadOnlyStore(path) as store:
            gen = generation(store)
            stats = build_statistics(store)
            output = ROOT / "statistics" / (gen + ".json")
            output.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(output, stats)
            sidecars[output.name] = sha(output)
            if name == "live-mock":
                continue
            roles = (
                [name.rsplit("-", 1)[1]]
                if name.endswith(("-calibration", "-evaluation"))
                else ["calibration", "evaluation"]
            )
            for role in roles:
                tasks.append(
                    {
                        "dataset": name.split("-")[0],
                        "role": role,
                        "index": path,
                        "generation": gen,
                        "requests": queries(store, protocol[role + "_seed"], role),
                    }
                )
    atomic_json(
        ROOT / "workloads.json",
        {
            "protocol": ANALYTICAL_PROTOCOL,
            "protocol_sha256": sha(PROTOCOL),
            "statistics_sha256": sidecars,
            "tasks": tasks,
        },
    )
    print(
        json.dumps(
            {"frozen": str(ROOT / "workloads.json"), "requests": sum(len(t["requests"]) for t in tasks)}
        ),
        flush=True,
    )


def measure(role, costs=None):
    workloads = json.loads((ROOT / "workloads.json").read_text())
    protocol = json.loads(PROTOCOL.read_text())
    if workloads["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("Protocol changed after workload freeze")
    results, checks = [], 0
    for task in workloads["tasks"]:
        if task["role"] != role:
            continue
        with ReadOnlyStore(task["index"]) as store:
            if generation(store) != task["generation"]:
                raise ValueError("Frozen data generation changed")
            stats_path = ROOT / "statistics" / (task["generation"] + ".json")
            if sha(stats_path) != workloads["statistics_sha256"][stats_path.name]:
                raise ValueError("Frozen statistics changed")
            stats = validate_statistics(store, json.loads(stats_path.read_text()))
            planner = AnalyticalPlanner(costs, {task["generation"]: stats})
            oracle = AnalyticalReference(store)
            rng = random.Random(protocol[role + "_seed"])
            requests = list(task["requests"])
            rng.shuffle(requests)
            for index, entry in enumerate(requests):
                q = AnalyticalQuery.model_validate(entry["query"])
                # Independent SQL checks and warmup are outside execution timing.
                for plan in ANALYTICAL_PLANS:
                    result = execute_analytical(store, q, plan)
                    oracle.check(q, result)
                    checks += 1
                    if result["has_more"]:
                        after = q.model_copy(update={"after": result["next_cursor"]})
                        oracle.check(after, execute_analytical(store, after, plan), page_offset=q.page_size)
                        checks += 1
                trials = {p: [] for p in ANALYTICAL_PLANS}
                for repeat in range(protocol["repetitions"]):
                    plans = list(ANALYTICAL_PLANS)
                    rng.shuffle(plans)
                    for plan in plans:
                        result = execute_analytical(store, q, plan)
                        trials[plan].append(result)
                actual = {}
                for plan, runs in trials.items():
                    median = statistics.median(r["elapsed_ms"] for r in runs)
                    actual[plan] = {
                        "plan": plan,
                        "elapsed_ms": median,
                        "demand": q.demand,
                        "work": runs[-1]["work"],
                        "trials_ms": [r["elapsed_ms"] for r in runs],
                    }
                start = perf_counter()
                explain = planner.choose(store, q) if costs else None
                planner_ms = (perf_counter() - start) * 1000 if costs else None
                if explain:
                    oracle.check(q, execute_analytical(store, q, explain["selected"]))
                    checks += 1
                results.append(
                    {
                        "dataset": task["dataset"],
                        "generation": task["generation"],
                        "template": entry["template"],
                        "query": q.model_dump(),
                        "actual": actual,
                        "explain": explain,
                        "planner_ms": planner_ms,
                    }
                )
                if (index + 1) % 16 == 0:
                    print(
                        json.dumps(
                            {
                                "role": role,
                                "dataset": task["dataset"],
                                "completed": index + 1,
                                "total": len(requests),
                            }
                        ),
                        flush=True,
                    )
            oracle.close()
    return {
        "status": "complete",
        "role": role,
        "sql_checks": checks,
        "results": results,
        "implementation": implementation(),
        "workloads_sha256": sha(ROOT / "workloads.json"),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "timing": "warm local execution median, randomized alternative order; oracle outside timer",
        },
    }


def summarize(report):
    rows = []
    for dataset in sorted({r["dataset"] for r in report["results"]}):
        values = [r for r in report["results"] if r["dataset"] == dataset]
        chosen = Counter(r["explain"]["selected"] for r in values)
        fastest = Counter(min(r["actual"], key=lambda p: r["actual"][p]["elapsed_ms"]) for r in values)
        regrets = [
            r["actual"][r["explain"]["selected"]]["elapsed_ms"]
            / min(a["elapsed_ms"] for a in r["actual"].values())
            for r in values
        ]
        total = sum(r["actual"][r["explain"]["selected"]]["elapsed_ms"] for r in values)
        fixed = {p: sum(r["actual"][p]["elapsed_ms"] for r in values) for p in ANALYTICAL_PLANS}
        rows.append(
            {
                "dataset": dataset,
                "queries": len(values),
                "chosen": dict(chosen),
                "fastest": dict(fastest),
                "regret_p50": float(np.median(regrets)),
                "regret_p95": float(np.quantile(regrets, 0.95)),
                "within_10_percent": sum(r <= 1.1 for r in regrets),
                "chosen_execution_ms": total,
                "planning_ms": sum(r["planner_ms"] for r in values),
                "fixed_execution_ms": fixed,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["freeze", "calibrate", "evaluate"])
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze()
        return
    if args.phase == "calibrate":
        if (ROOT / "model.json").exists():
            raise ValueError("Existing analytical model is frozen")
        report = measure("calibration")
        atomic_json(ROOT / "calibration.json", report)
        samples = [a for r in report["results"] for a in r["actual"].values()]
        costs = AnalyticalCosts.fit(samples)
        work = json.loads((ROOT / "workloads.json").read_text())
        atomic_json(
            ROOT / "model.json",
            {
                "protocol": ANALYTICAL_PROTOCOL,
                "coefficients": costs.as_dict(),
                "implementation": implementation(),
                "workloads_sha256": sha(ROOT / "workloads.json"),
                "statistics_sha256": work["statistics_sha256"],
                "calibration_sha256": sha(ROOT / "calibration.json"),
            },
        )
        print(
            json.dumps({"calibration_requests": len(report["results"]), "sql_checks": report["sql_checks"]}),
            flush=True,
        )
    else:
        if (ROOT / "summary.json").exists():
            raise ValueError("Completed analytical evaluation is immutable")
        model = json.loads((ROOT / "model.json").read_text())
        if model["implementation"] != implementation() or model["workloads_sha256"] != sha(
            ROOT / "workloads.json"
        ):
            raise ValueError("Analytical implementation or workload changed after calibration")
        report = measure("evaluation", AnalyticalCosts(model["coefficients"]))
        report["model_sha256"] = sha(ROOT / "model.json")
        atomic_json(ROOT / "evaluation.json", report)
        summary = {
            "status": "complete",
            "protocol": ANALYTICAL_PROTOCOL,
            "model_sha256": sha(ROOT / "model.json"),
            "evaluation_sha256": sha(ROOT / "evaluation.json"),
            "sql_checks": report["sql_checks"],
            "requests": len(report["results"]),
            "strata": summarize(report),
        }
        atomic_json(ROOT / "summary.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
