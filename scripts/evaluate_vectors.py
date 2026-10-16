"""Resumable frozen authored-text vector calibration, fit and held-out evaluation."""

import argparse
import hashlib
import json
import platform
import random
import resource
import statistics
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import scipy
from scipy.optimize import nnls

from evidence_planner.engine import VECTOR_FEATURES, SemanticQuery, UnifiedPlanner
from evidence_planner.evaluation import latency_summary
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vector_evaluation import (
    candidate_key,
    check_numpy,
    quality,
    route_summary,
    selected_key,
)
from evidence_planner.vectors import VectorStore, normalize

ROOT = Path("artifacts/evaluation/vector-v1")
PROTOCOL = Path("docs/evaluation/vector-protocol-v1.json")
SOURCES = [
    "scripts/evaluate_vectors.py",
    "src/evidence_planner/vector_evaluation.py",
    "src/evidence_planner/vectors.py",
    "src/evidence_planner/vector_metadata.py",
    "src/evidence_planner/engine.py",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def binding(track):
    workloads = read(ROOT / "workloads.json")
    if workloads["protocol_sha256"] != sha(PROTOCOL):
        raise ValueError("Frozen protocol changed")
    d = workloads["tracks"][track]
    for name, expected in d["index_files_sha256"].items():
        if sha(Path(d["index"]) / name) != expected:
            raise ValueError("Frozen vector/ANN generation changed")
    embedding = read(ROOT / "query-embeddings.json")
    if embedding["file_sha256"] != sha(ROOT / "query-embeddings.npy") or embedding["protocol_sha256"] != sha(
        PROTOCOL
    ):
        raise ValueError("Frozen query embeddings changed")
    return d, {
        "protocol_sha256": sha(PROTOCOL),
        "workloads_sha256": sha(ROOT / "workloads.json"),
        "query_embeddings_sha256": sha(ROOT / "query-embeddings.npy"),
        "implementation": {s: sha(s) for s in SOURCES},
    }


def parameters(key, nlist):
    plan = key[:3]
    if plan in ("P05", "P06"):
        return {"plan": plan, "mode": "exact"}
    breadth = key[4:]
    nprobe = nlist if breadth == "all" else int(breadth)
    return {
        "plan": plan,
        "mode": "exact" if breadth == "all" else "approximate",
        "nprobe": nprobe,
        "ef_search": max(16, nprobe),
    }


def benchmark_case(store, request, vector, protocol):
    keys = protocol["variants_k5" if request["k"] == 5 else "variants_k23"]
    stable_seed = int(hashlib.sha256(request["id"].encode()).hexdigest()[:12], 16)
    rng = random.Random(protocol["random_order_seed"] + stable_seed)
    scores = np.asarray(store.vectors) @ normalize(vector.reshape(1, -1))[0]
    eligible = [
        i for i, r in enumerate(store.records) if all(r.get(f) == v for f, v in request["filters"].items())
    ]
    if len(eligible) != request["eligible"]:
        raise ValueError("Frozen eligible population changed")
    truth = store.search(vector, filters=request["filters"], k=request["k"], plan="P05")
    errors = [
        {"plan": "numpy_reference", "error": e}
        for e in check_numpy(truth["hits"], scores, eligible, store.ids, request["k"])
    ]
    answers, timings, hydration = {}, {p: [] for p in keys}, {p: [] for p in keys}
    checked = 1
    for iteration in range(protocol["warmups"] + protocol["repetitions"]):
        order = list(keys)
        rng.shuffle(order)
        for key in order:
            start = perf_counter()
            result = store.search(
                vector, filters=request["filters"], k=request["k"], **parameters(key, store.ivf.nlist)
            )
            wall = (perf_counter() - start) * 1000
            checked += 1
            wanted = [h["id"] for h in truth["hits"]]
            found = [h["id"] for h in result["hits"]]
            if result["complete"] and found != wanted:
                errors.append(
                    {
                        "plan": key,
                        "iteration": iteration,
                        "error": "exact_stable_ids_disagree",
                        "wanted": wanted,
                        "found": found,
                    }
                )
            if any(
                any(
                    store.records[store.positions[h["id"]]].get(f) != v for f, v in request["filters"].items()
                )
                for h in result["hits"]
            ):
                errors.append({"plan": key, "iteration": iteration, "error": "ineligible_result"})
            started = perf_counter()
            hydrated = [store.record(h["id"]) for h in result["hits"]]
            hydrate_ms = (perf_counter() - started) * 1000
            if [r["id"] for r in hydrated] != found:
                errors.append({"plan": key, "iteration": iteration, "error": "hydration_ids_disagree"})
            if iteration >= protocol["warmups"]:
                timings[key].append(wall)
                hydration[key].append(hydrate_ms)
            answers[key] = result
    for key, result in answers.items():
        result["quality"] = quality(result["hits"], truth["hits"], store.records, scores, store.positions)
        result["recall_at_5"] = result["quality"]["strict_id_recall"] if request["k"] == 5 else None
        result["execution_internal_ms"] = result["elapsed_ms"]
        result["elapsed_ms"] = statistics.median(timings[key])
        result["hydration_ms"] = statistics.median(hydration[key])
    return {
        **request,
        "answers": answers,
        "timings_ms": timings,
        "hydration_raw_ms": hydration,
        "errors": errors,
        "checked_executions": checked,
    }


def evaluate_contracts(store, request, vector, measured, planner, protocol):
    contracts = [("exact", "exact", None)]
    if request["k"] == 5:
        contracts += [
            ("approximate_unconstrained", "approximate", None),
            ("approximate_mean_0.90", "approximate", 0.9),
            ("approximate_mean_0.99", "approximate", 0.99),
        ]
    cases = []
    for name, mode, target in contracts:
        query = SemanticQuery(
            filters=request["filters"], k=request["k"], mode=mode, minimum_mean_recall=target
        )
        total, planning, hydration, errors = [], [], [], []
        for _ in range(protocol["repetitions"]):
            started = perf_counter()
            run = planner.run(query, vector=vector, vectors=store, query_model=store.manifest["model"])
            hstart = perf_counter()
            [store.record(h["id"]) for h in run["execution"]["hits"]]
            hydration.append((perf_counter() - hstart) * 1000)
            total.append((perf_counter() - started) * 1000)
            planning.append(run["explain"]["planning_ms"])
            key = selected_key(run["explain"], store.ivf.nlist)
            if [h["id"] for h in run["execution"]["hits"]] != [
                h["id"] for h in measured["answers"][key]["hits"]
            ]:
                errors.append("selected_reexecution_disagrees")
        explain = run["explain"]
        allowed = {candidate_key(c, store.ivf.nlist): c["estimated_ms"] for c in explain["candidates"]}
        cases.append(
            {
                "id": request["id"],
                "query_id": request["query_id"],
                "template": request["template"],
                "k": request["k"],
                "eligible": request["eligible"],
                "contract": name,
                "target": target,
                "selected": key,
                "selected_recall": measured["answers"][key]["quality"]["strict_id_recall"],
                "allowed": list(allowed),
                "estimated_ms": allowed,
                "explain": explain,
                "alternatives_search_ms": {p: a["elapsed_ms"] for p, a in measured["answers"].items()},
                "alternatives_total_ms": {
                    p: statistics.median(
                        a + b for a, b in zip(measured["timings_ms"][p], measured["hydration_raw_ms"][p])
                    )
                    for p in measured["answers"]
                },
                "total_ms": latency_summary(total),
                "total_raw_ms": total,
                "planning_ms": latency_summary(planning),
                "planning_raw_ms": planning,
                "hydration_raw_ms": hydration,
                "errors": errors,
            }
        )
    return cases


def run(track, role, protocol):
    d, bound = binding(track)
    destination = ROOT / role / f"{track}.json"
    destination.parent.mkdir(exist_ok=True)
    model = None
    if role == "evaluation":
        bound["models_sha256"] = sha(ROOT / "models.json")
        model = read(ROOT / "models.json")
        if model["implementation"] != bound["implementation"]:
            raise ValueError("Implementation changed after fitting")
    report = (
        read(destination)
        if destination.exists()
        else {
            "binding": bound,
            "status": "running",
            "track": track,
            "role": role,
            "results": [],
            "contracts": [],
        }
    )
    if report["binding"] != bound:
        raise ValueError("Checkpoint bindings differ; preserve prior run and version the study")
    if report["status"] == "complete":
        print(json.dumps({"track": track, "role": role, "reused_complete": True}), flush=True)
        return
    started = perf_counter()
    store = VectorStore(d["index"])
    report["resource_load_ms"] = (perf_counter() - started) * 1000
    report["ann_load_ms"] = store.preload_ann()
    report["versions"] = {
        "python": platform.python_version(),
        "faiss": faiss.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "faiss_threads": faiss.omp_get_max_threads(),
        "platform": platform.platform(),
    }
    report["index_manifest"] = store.manifest
    report["ann_build"] = {
        "nlist": store.ivf.nlist,
        "descriptor": d["descriptor"],
        "evidence": read(d["descriptor"]).get(
            "ann", "existing corpus ANN; hashes frozen; build timing retained in development report"
        ),
    }
    report["index_disk_bytes"] = sum(p.stat().st_size for p in store.path.rglob("*") if p.is_file())
    vectors = np.load(ROOT / "query-embeddings.npy", allow_pickle=False)
    requests = [r for r in d["requests"] if r["role"] == role]
    random.Random(protocol["random_order_seed"]).shuffle(requests)
    done = {r["id"] for r in report["results"]}
    planner = UnifiedPlanner(vector_report=model["tracks"][track]) if model else None
    try:
        for request in requests:
            if request["id"] in done:
                continue
            measured = benchmark_case(store, request, vectors[request["vector_position"]], protocol)
            report["results"].append(measured)
            if planner:
                report["contracts"].extend(
                    evaluate_contracts(
                        store, request, vectors[request["vector_position"]], measured, planner, protocol
                    )
                )
            report["rss_peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # macOS bytes
            atomic_json(destination, report)
            if len(report["results"]) % 8 == 0:
                print(
                    json.dumps(
                        {"track": track, "role": role, "done": len(report["results"]), "total": len(requests)}
                    ),
                    flush=True,
                )
        report["status"] = (
            "failed" if any(r["errors"] for r in report["results"] + report["contracts"]) else "complete"
        )
        atomic_json(destination, report)
    finally:
        store.close()
    if report["status"] != "complete":
        raise ValueError(f"Preserved exact/reference disagreement in {destination}")


def fit(protocol):
    tracks, hashes, implementation = {}, {}, None
    for track in protocol["tracks"]:
        path = ROOT / "calibration" / f"{track}.json"
        r = read(path)
        _, bound = binding(track)
        if r["status"] != "complete" or r["binding"] != bound:
            raise ValueError("Calibration incomplete or changed")
        hashes[str(path)] = sha(path)
        implementation = bound["implementation"]
        x, y = [], []
        for c in r["results"]:
            for p in ("P05", "P06"):
                a = c["answers"][p]
                w = a["work"]
                x.append(
                    [
                        1,
                        w["vector_build_rows"],
                        w["vector_comparisons"],
                        w["scanned"],
                        w["postings"],
                        w["fetches"],
                    ]
                )
                y.append(a["elapsed_ms"])
        matrix = np.asarray(x, dtype=float)
        scale = np.maximum(np.linalg.norm(matrix, axis=0), 1e-9)
        coeff, _ = nnls(matrix / scale, np.asarray(y))
        tracks[track] = {
            "index_manifest": r["index_manifest"],
            "feature_names": VECTOR_FEATURES,
            "weights_ms": (coeff / scale).tolist(),
            "ann_build": r["ann_build"],
            "ann_calibration": r["results"],
            "results": [],
            "qualification": "Frozen authored-text calibration only; ANN mean recall at k5 is not a per-query guarantee. See vector-external-text-v1.",
        }
        UnifiedPlanner(vector_report=tracks[track])
    value = {
        "protocol_sha256": sha(PROTOCOL),
        "implementation": implementation,
        "calibration_sha256": hashes,
        "tracks": tracks,
    }
    destination = ROOT / "models.json"
    if destination.exists() and read(destination) != json.loads(json.dumps(value)):
        raise ValueError("Frozen fitted model differs; create a new study version")
    atomic_json(destination, value)
    atomic_json(
        "docs/evaluation/vector-fitted-model-v1.json",
        {
            "protocol_sha256": sha(PROTOCOL),
            "models_sha256": sha(destination),
            "calibration_sha256": hashes,
            "implementation": implementation,
            "tracks": {
                t: {
                    "index_manifest": r["index_manifest"],
                    "feature_names": r["feature_names"],
                    "weights_ms": r["weights_ms"],
                    "ann_models": {
                        k: {"weights_ms": v[0].tolist(), "mean_recall_at_5": v[1]}
                        for k, v in UnifiedPlanner(vector_report=r).ann_models.items()
                    },
                }
                for t, r in tracks.items()
            },
        },
    )
    print(json.dumps({"fitted_tracks": list(tracks), "models_sha256": sha(destination)}), flush=True)


def summarize(protocol):
    model = read(ROOT / "models.json")
    tracks = {}
    for track in protocol["tracks"]:
        report = read(ROOT / "evaluation" / f"{track}.json")
        calibration = ROOT / "calibration" / f"{track}.json"
        if (
            report["status"] != "complete"
            or report["binding"]["models_sha256"] != sha(ROOT / "models.json")
            or model["calibration_sha256"][str(calibration)] != sha(calibration)
        ):
            raise ValueError("Final bindings incomplete")
        contract_groups = {}
        for name in sorted({c["contract"] + f"-k{c['k']}" for c in report["contracts"]}):
            rows = [c for c in report["contracts"] if c["contract"] + f"-k{c['k']}" == name]
            contract_groups[name] = {
                **route_summary(rows),
                "nonempty": route_summary([r for r in rows if r["eligible"]]),
                "templates": {
                    t: route_summary([r for r in rows if r["template"] == t])
                    for t in sorted({r["template"] for r in rows})
                },
            }
        quality_rows = [r for r in report["results"] if r["k"] == 5]
        tracks[track] = {
            "report_sha256": sha(ROOT / "evaluation" / f"{track}.json"),
            "count": report["index_manifest"]["count"],
            "resource_load_ms": report["resource_load_ms"],
            "ann_load_ms": report["ann_load_ms"],
            "index_disk_bytes": report["index_disk_bytes"],
            "warm_process_peak_rss_so_far_bytes": report["rss_peak_bytes"],
            "checked_physical_executions": sum(r["checked_executions"] for r in report["results"])
            + len(report["contracts"]) * protocol["repetitions"],
            "quality": {
                p: {
                    "mean_strict_id_recall": statistics.mean(
                        r["answers"][p]["quality"]["strict_id_recall"] for r in quality_rows
                    ),
                    "minimum_strict_id_recall": min(
                        r["answers"][p]["quality"]["strict_id_recall"] for r in quality_rows
                    ),
                    "mean_boundary_score_recall": statistics.mean(
                        r["answers"][p]["quality"]["boundary_score_recall"] for r in quality_rows
                    ),
                    "by_template": {
                        t: statistics.mean(
                            r["answers"][p]["quality"]["strict_id_recall"]
                            for r in quality_rows
                            if r["template"] == t
                        )
                        for t in sorted({r["template"] for r in quality_rows})
                    },
                }
                for p in protocol["variants_k5"]
            },
            "contracts": contract_groups,
        }
    result = {
        "status": "complete",
        "protocol_sha256": sha(PROTOCOL),
        "models_sha256": sha(ROOT / "models.json"),
        "tracks": tracks,
        "query_embedding": read(ROOT / "query-embeddings.json"),
        "limits": protocol["limits"],
        "scope": "Vector cost routing and nearest-vector recall only; not full-project or source-QA completion.",
    }
    atomic_json(ROOT / "summary.json", result)
    atomic_json("docs/results/vector-evaluation-v1.json", result)
    print(
        json.dumps(
            {"tracks": {t: {k: v["chosen"] for k, v in r["contracts"].items()} for t, r in tracks.items()}}
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["calibration", "fit", "evaluation", "summary"], required=True)
    parser.add_argument("--track", action="append")
    args = parser.parse_args()
    protocol = read(PROTOCOL)
    if args.phase == "fit":
        fit(protocol)
    elif args.phase == "summary":
        summarize(protocol)
    else:
        for track in args.track or protocol["tracks"]:
            run(track, args.phase, protocol)


if __name__ == "__main__":
    main()
