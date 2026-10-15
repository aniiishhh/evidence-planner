"""Real-embedding exact and ANN development benchmark, explicit recall contracts."""

import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from evidence_planner.engine import VECTOR_FEATURES, vector_work
from evidence_planner.vectors import VectorStore


def features(r):
    w = r["work"]
    return [1, w["vector_build_rows"], w["vector_comparisons"], w["scanned"], w["postings"], w["fetches"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", action="store_true")
    args = parser.parse_args()
    report_file = "artifacts/semantic-corpus.json" if args.corpus else "artifacts/semantic-pilot.json"
    pilot = json.loads(Path(report_file).read_text())
    store = VectorStore(pilot["index"])
    rng = random.Random(510)
    # Distinct real vectors stand in as semantic query vectors for operator calibration.
    train_positions = rng.sample(range(len(store.ids)), 8)
    eval_positions = rng.sample([i for i in range(len(store.ids)) if i not in train_positions], 8)
    subsets = {"all": store.ids, "sparse": store.ids[::30], "medium": store.ids[::4]}
    paper_ids = sorted(
        {r["paper_id"] for r in store.records},
        key=lambda p: (store.metadata.stats["counts"]["paper_id"][p], p),
    )
    if args.corpus:
        paper_ids = [paper_ids[round(i * (len(paper_ids) - 1) / 4)] for i in range(5)]
    for paper in paper_ids:
        subsets[paper] = [r["id"] for r in store.records if r["paper_id"] == paper]

    def restriction(name, ids):
        return {"filters": {"paper_id": name}} if name in paper_ids else {"eligible": ids}

    calibration, results, ann_calibration = [], [], []
    calibration_truth = {}
    for i in train_positions:
        for name, ids in subsets.items():
            for plan in ("P05", "P06"):
                runs = [
                    store.search(store.vectors[i], **restriction(name, ids), k=5, plan=plan) for _ in range(3)
                ]
                r = dict(runs[0], elapsed_ms=statistics.median(x["elapsed_ms"] for x in runs))
                calibration.append(r)
                if plan == "P05":
                    calibration_truth[i, name] = [h["id"] for h in r["hits"]]
    x = np.asarray([features(r) for r in calibration], dtype=float)
    scale = np.maximum(np.linalg.norm(x, axis=0), 1e-9)
    coeff, _ = nnls(x / scale, np.asarray([r["elapsed_ms"] for r in calibration]))
    weights = coeff / scale
    ann_build = store.build_ann()
    # ANN costs/quality fit only on calibration query vectors. Held-out rows below
    # never feed the selector's coefficients or its mean-recall eligibility.
    for i in train_positions:
        for name, ids in subsets.items():
            answers = {}
            truth_ids = calibration_truth[i, name]
            truth = set(truth_ids)
            variants = [
                (plan, breadth)
                for plan in ("P07", "P08")
                for breadth in ((4, 32, "all") if plan == "P08" else (4, 32))
            ]
            rng.shuffle(variants)
            for plan, breadth in variants:
                probe = store.ivf.nlist if breadth == "all" else breadth
                runs = [
                    store.search(
                        store.vectors[i],
                        **restriction(name, ids),
                        k=5,
                        plan=plan,
                        mode="approximate",
                        ef_search=max(16, probe),
                        nprobe=probe,
                    )
                    for _ in range(3)
                ]
                result = dict(runs[0], elapsed_ms=statistics.median(r["elapsed_ms"] for r in runs))
                result["recall_at_5"] = (
                    len({h["id"] for h in result["hits"]} & truth) / len(truth) if truth else 1
                )
                if result["complete"]:
                    assert [h["id"] for h in result["hits"]] == truth_ids
                answers[f"{plan}-{breadth}"] = result
            ann_calibration.append(
                {"query_position": i, "subset": name, "eligible": len(ids), "answers": answers}
            )
    for i in eval_positions:
        for name, ids in subsets.items():
            answers = {}
            for plan in ("P05", "P06"):
                runs = [
                    store.search(store.vectors[i], **restriction(name, ids), k=5, plan=plan) for _ in range(3)
                ]
                answers[plan] = dict(runs[0], median_ms=statistics.median(r["elapsed_ms"] for r in runs))
            assert [h["id"] for h in answers["P05"]["hits"]] == [h["id"] for h in answers["P06"]["hits"]]
            truth = {h["id"] for h in answers["P05"]["hits"]}
            for plan in ("P07", "P08"):
                for breadth in (4, 32, "all") if plan == "P08" else (4, 32):
                    probe = store.ivf.nlist if breadth == "all" else breadth
                    result = store.search(
                        store.vectors[i],
                        **restriction(name, ids),
                        k=5,
                        plan=plan,
                        mode="approximate",
                        ef_search=max(16, probe),
                        nprobe=probe,
                    )
                    result["recall_at_5"] = (
                        len({h["id"] for h in result["hits"]} & truth) / len(truth) if truth else 1
                    )
                    if result["complete"]:
                        assert [h["id"] for h in result["hits"]] == [
                            h["id"] for h in answers["P05"]["hits"]
                        ], (i, name, plan)
                    answers[f"{plan}-{breadth}"] = result
            n, m = len(store.ids), len(ids)
            # Use the same cost feature contract as the live planner. Paper subsets
            # pay actual RocksDB metadata costs; ordinal masks are explicit controls.
            metadata = {"paper_id": name} if name in paper_ids else {}
            est = {p: float(np.dot(weights, vector_work(n, m, 5, p, metadata))) for p in ("P05", "P06")}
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
        "feature_names": VECTOR_FEATURES,
        "weights_ms": weights.tolist(),
        "ann_build": ann_build,
        "ann_calibration": ann_calibration,
        "results": results,
        "qualification": "Real Voyager embeddings; query vectors sampled from corpus, development operator test, not independent relevance evaluation. "
        "ANN cost/mean-recall models fit only on disjoint calibration query vectors. ANN recall measured against exact vectors, not source truth; live inference costs excluded.",
    }
    output = Path(
        "artifacts/vector-corpus-benchmark.json" if args.corpus else "artifacts/vector-benchmark.json"
    )
    if output.exists():
        from hashlib import sha256

        history = Path("artifacts/development-history")
        history.mkdir(exist_ok=True)
        old = output.read_bytes()
        (history / (output.stem + "-" + sha256(old).hexdigest()[:16] + ".json")).write_bytes(old)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(output)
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
