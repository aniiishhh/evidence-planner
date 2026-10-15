"""Real-embedding exact and ANN development benchmark, explicit recall contracts."""

import json
import random
import statistics
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from evidence_planner.vectors import VectorStore


def features(r):
    w = r["work"]
    return [1, w["vector_build_rows"], w["vector_comparisons"], w["scanned"]]


def main():
    pilot = json.loads(Path("artifacts/semantic-pilot.json").read_text())
    store = VectorStore(pilot["index"])
    rng = random.Random(510)
    # Distinct real vectors stand in as semantic query vectors for operator calibration.
    train_positions = rng.sample(range(len(store.ids)), 8)
    eval_positions = rng.sample([i for i in range(len(store.ids)) if i not in train_positions], 8)
    subsets = {"all": store.ids, "sparse": store.ids[::30], "medium": store.ids[::4]}
    for paper in sorted({r["paper_id"] for r in store.records}):
        subsets[paper] = [r["id"] for r in store.records if r["paper_id"] == paper]
    calibration, results = [], []
    for i in train_positions:
        for name, ids in subsets.items():
            for plan in ("P05", "P06"):
                runs = [store.search(store.vectors[i], eligible=ids, k=5, plan=plan) for _ in range(3)]
                r = dict(runs[0], elapsed_ms=statistics.median(x["elapsed_ms"] for x in runs))
                calibration.append(r)
    x = np.asarray([features(r) for r in calibration], dtype=float)
    scale = np.maximum(np.linalg.norm(x, axis=0), 1e-9)
    coeff, _ = nnls(x / scale, np.asarray([r["elapsed_ms"] for r in calibration]))
    weights = coeff / scale
    ann_build = store.build_ann()
    for i in eval_positions:
        for name, ids in subsets.items():
            answers = {}
            for plan in ("P05", "P06"):
                runs = [store.search(store.vectors[i], eligible=ids, k=5, plan=plan) for _ in range(3)]
                answers[plan] = dict(runs[0], median_ms=statistics.median(r["elapsed_ms"] for r in runs))
            assert [h["id"] for h in answers["P05"]["hits"]] == [h["id"] for h in answers["P06"]["hits"]]
            truth = {h["id"] for h in answers["P05"]["hits"]}
            for plan in ("P07", "P08"):
                for breadth in (4, 32):
                    result = store.search(
                        store.vectors[i],
                        eligible=ids,
                        k=5,
                        plan=plan,
                        mode="approximate",
                        ef_search=max(16, breadth),
                        nprobe=breadth,
                    )
                    result["recall_at_5"] = (
                        len({h["id"] for h in result["hits"]} & truth) / len(truth) if truth else 1
                    )
                    answers[f"{plan}-{breadth}"] = result
            n, m = len(store.ids), len(ids)
            # P06 prefix estimate uses independence, never hindsight vector ranks.
            prefix = min(n, max(10, int(5 * n / max(1, m)) + 1))
            expansions, current = 1, 10
            while current < prefix:
                current *= 2
                expansions += 1
            est = {
                "P05": float(np.dot(weights, [1, m, m, min(m, 10)])),
                "P06": float(np.dot(weights, [1, 0, n * expansions, min(n, current)])),
            }
            selected = min(est, key=est.get)
            results.append(
                {
                    "query_position": i,
                    "subset": name,
                    "eligible": m,
                    "estimated_ms": est,
                    "selected": selected,
                    "answers": answers,
                }
            )
    report = {
        "index_manifest": store.manifest,
        "calibration_queries": train_positions,
        "evaluation_queries": eval_positions,
        "feature_names": ["setup", "subset_build_rows", "distance_rows", "returned_rows"],
        "weights_ms": weights.tolist(),
        "ann_build": ann_build,
        "results": results,
        "qualification": "Real Voyager embeddings; query vectors sampled from corpus, development operator test, not independent relevance evaluation. "
        "ANN recall measured against exact vectors, not source truth; live inference costs excluded.",
    }
    Path("artifacts/vector-benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "queries": len(results),
                "choices": {p: sum(r["selected"] == p for r in results) for p in ("P05", "P06")},
                "ann_build": ann_build,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
