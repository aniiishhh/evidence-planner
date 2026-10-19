"""One isolated, stratified post-idle route audit after overall QA has stopped."""

import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import median
from unittest.mock import patch

import httpx
import numpy as np
from refresh_estimator import semantic_signature, typed

from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/revamp/overall-qa-v1")


def main():
    read(ROOT / "complete.json")  # Never time routes concurrently with the inference batch.
    manifest = read(ROOT / "manifest.json")
    if any(sha(p) != value for p, value in manifest["code"].items()):
        raise ValueError("Production changed after QA")
    groups = defaultdict(list)
    for q in manifest["questions"]:
        name = digest(q["id"])[:20] + ".json"
        saved = read(ROOT / "engine" / name)
        if saved["operations"]:
            groups[q["kind"]].append(
                {
                    "id": q["id"],
                    "kind": q["kind"],
                    "question": q["question"],
                    "operations": saved["operations"],
                    "vector_path": str(ROOT / "vectors" / name.replace(".json", ".npz")),
                }
            )
    for q in read("data/revamp/corpus-v1/qa/chart-demo-v1.json")["questions"]:
        response = read(f"artifacts/revamp/curated-chart-v1/engine/{q['id']}.json")["response"]
        raw = response["query"]
        queries = raw.get("retrieval_steps", [raw])
        ops = [
            {
                "type": "RetrievalQuery",
                "query": {k: v for k, v in op.items() if k in RetrievalQuery.model_fields},
                "selected": response["steps"][i]["selected"],
                "vector_key": None,
            }
            for i, op in enumerate(queries)
        ]
        groups["visual_chart"].append(
            {
                "id": q["id"],
                "kind": "visual_chart",
                "question": q["question"],
                "operations": ops,
                "vector_path": None,
            }
        )
    selected = []
    for kind, cases in sorted(groups.items()):
        seen, picked = set(), []
        for case in sorted(cases, key=lambda c: digest(c["id"])):
            for index, op in enumerate(case["operations"]):
                shape = op["query"].get("kind", op["type"]) + ":" + str(op["query"].get("operation"))
                if shape not in seen and case["id"] not in {p["id"] for p in picked}:
                    picked.append(case | {"operation_index": index})
                    seen.add(shape)
                    break
            if len(picked) == 4:
                break
        for case in sorted(cases, key=lambda c: digest(c["id"])):
            if len(picked) == 4:
                break
            if case["id"] not in {p["id"] for p in picked}:
                picked.append(case | {"operation_index": 0})
        selected.extend(picked)
    protocol = {
        "cases": selected,
        "script_sha256": sha(__file__),
        "qa_manifest_sha256": sha(ROOT / "manifest.json"),
        "policy": "Up to four executable questions per category, selected by operator shape then stable hash, "
        "without using answer grades or timing outcomes. Two samples per eligible route, reversed order; "
        "one second idle outside timers before every route. All output signatures must agree. "
        "No network calls, retraining, route overrides or score/timing retries.",
    }
    target = ROOT / "audit-workload.json"
    if target.exists() and read(target) != protocol:
        raise ValueError("Frozen audit changed")
    atomic_json(target, protocol)
    api = EvidenceAPI(Path.cwd(), descriptor_path="data/revamp/corpus-v1/searchable.json", verify=False)
    if not api.cost_model:
        raise ValueError("Calibrated estimator not loaded")
    try:
        with patch.object(httpx.Client, "send", side_effect=RuntimeError("Offline audit: cache miss")):
            for case in selected:
                path = ROOT / "route-audit" / (digest(case["id"])[:20] + ".json")
                if path.exists():
                    continue
                op = case["operations"][case["operation_index"]]
                query = typed(op)
                try:
                    if case["vector_path"] and op["vector_key"]:
                        with np.load(case["vector_path"], allow_pickle=False) as vectors:
                            vector = vectors[op["vector_key"]]
                    elif isinstance(query, RetrievalQuery):
                        vector, _ = api.question_embedding(query.question)
                    else:
                        vector = None
                    routes = [p["id"] for p in api.plans(query) if p["eligible"]]
                    observations, predictions, signatures = defaultdict(list), defaultdict(list), []
                    for order in (routes, list(reversed(routes))):
                        for route in order:
                            time.sleep(1)
                            plan = next(p for p in api.plans(query) if p["id"] == route)
                            predictions[route].append(plan["estimated_ms"])
                            result = api.execute(query, route, vector)
                            observations[route].append(result["observed_ms"])
                            signatures.append(semantic_signature(result["signature"]))
                    if len(set(signatures)) != 1:
                        raise ValueError("Physical alternatives disagree")
                    timings = {r: median(v) for r, v in observations.items()}
                    predicted = {r: median(v) for r, v in predictions.items()}
                    fastest = min(timings, key=timings.get)
                    chosen = op["selected"]
                    result = {
                        "status": "ok",
                        "id": case["id"],
                        "kind": case["kind"],
                        "query": op,
                        "selected": chosen,
                        "fastest": fastest,
                        "audit_model_selected": min(predicted, key=predicted.get),
                        "predicted_ms": predicted[chosen],
                        "observed_ms": timings[chosen],
                        "fastest_ms": timings[fastest],
                        "q_error": max(
                            predicted[chosen] / timings[chosen], timings[chosen] / predicted[chosen]
                        ),
                        "regret": timings[chosen] / timings[fastest],
                        "signature_agreement": True,
                        "samples_ms": dict(observations),
                        "all_predictions_ms": predicted,
                    }
                except Exception as exc:
                    result = {
                        "status": "error",
                        "id": case["id"],
                        "kind": case["kind"],
                        "error_type": type(exc).__name__,
                        "message": str(exc)[:200],
                    }
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(path, result)
                print(
                    json.dumps({"audit": case["id"], "kind": case["kind"], "status": result["status"]}),
                    flush=True,
                )
    finally:
        api.close()


if __name__ == "__main__":
    main()
