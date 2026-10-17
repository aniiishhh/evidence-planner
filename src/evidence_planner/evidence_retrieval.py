"""Generation-bound cost planning for exact mixed-evidence retrieval.

Reuse the database's UnifiedPlanner and native P05/P06/P08 operators. Cost
calibration uses source vectors, never questions, answers or benchmark labels.
"""

import hashlib
import json
import random
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import nnls

from .engine import VECTOR_FEATURES, SemanticQuery, UnifiedPlanner

EXACT_PATHS = ("P05", "P06", "P08")


def model_path(root, store):
    return Path(root) / "artifacts/mixed-planner" / f"{store.manifest['sha256']}.json"


def calibrate(store, *, seed=510, repeats=2):
    """Bounded measured calibration; exact IVF probes every list."""
    store.preload_ann()
    if store.ivf is None:
        raise ValueError("Build IVF before exact retrieval calibration")
    rng = random.Random(seed)
    positions = rng.sample(range(len(store.ids)), min(6, len(store.ids)))
    training, validation = positions[:4], positions[4:]
    papers = sorted(
        store.metadata.stats["counts"]["paper_id"],
        key=lambda p: (store.metadata.stats["counts"]["paper_id"][p], p),
    )
    scopes = [{}] + [{"paper_id": papers[i]} for i in sorted({0, len(papers) // 2, len(papers) - 1})]
    samples, ann_rows = [], []
    for pos in training:
        for filters in scopes:
            for k in (4, 12):
                answers = {}
                order = list(EXACT_PATHS)
                rng.shuffle(order)
                for plan in order:
                    runs = [
                        store.search(
                            store.vectors[pos], filters=filters, k=k, plan=plan, nprobe=store.ivf.nlist
                        )
                        for _ in range(repeats)
                    ]
                    result = runs[0]
                    result["elapsed_ms"] = median(r["elapsed_ms"] for r in runs)
                    answers[plan] = result
                    if plan in ("P05", "P06"):
                        w = result["work"]
                        samples.append(
                            (
                                [
                                    1,
                                    w["vector_build_rows"],
                                    w["vector_comparisons"],
                                    w["scanned"],
                                    w["postings"],
                                    w["fetches"],
                                ],
                                result["elapsed_ms"],
                            )
                        )
                truth = [h["id"] for h in answers["P05"]["hits"]]
                if any([h["id"] for h in r["hits"]] != truth for r in answers.values()):
                    raise ValueError("Exact access paths disagree; no costs published")
                ann_rows.append(
                    {
                        "query_position": pos,
                        "eligible": store.metadata.estimate(filters),
                        "k": k,
                        "filters": filters,
                        "answers": {
                            "P08-all": {"elapsed_ms": answers["P08"]["elapsed_ms"], "recall_at_5": 1.0}
                        },
                    }
                )
    x = np.asarray([s[0] for s in samples], dtype=float)
    scale = np.maximum(np.linalg.norm(x, axis=0), 1e-12)
    weights, _ = nnls(x / scale, np.asarray([s[1] for s in samples]))
    report = {
        "protocol": "mixed-exact-cost-v2",
        "index_manifest": store.manifest,
        "feature_names": VECTOR_FEATURES,
        "weights_ms": (weights / scale).tolist(),
        "ann_build": {"nlist": store.ivf.nlist},
        "ann_calibration": ann_rows,
        "results": [],
        "calibration_positions": training,
        "validation_positions": validation,
        "qualification": "Measured local warm search costs; source-vector probes, not relevance labels. "
        "P08 always probes every list. Embedding, synthesis and hydration are separate.",
    }
    planner = UnifiedPlanner(vector_report=report)
    checks = []
    for pos in validation:
        for filters in scopes:
            q = SemanticQuery(filters=filters, k=8)
            run = planner.run(
                q, vector=store.vectors[pos], vectors=store, query_model=store.manifest["model"]
            )
            timings, truth = {}, None
            for plan in EXACT_PATHS:
                result = store.search(
                    store.vectors[pos], filters=filters, k=8, plan=plan, nprobe=store.ivf.nlist
                )
                ids = [h["id"] for h in result["hits"]]
                truth = ids if truth is None else truth
                if ids != truth:
                    raise ValueError("Held-out exact routes disagree")
                timings[plan] = result["elapsed_ms"]
            checks.append(
                {
                    "query_position": pos,
                    "filters": filters,
                    "selected": run["explain"]["selected"],
                    "candidates": run["explain"]["candidates"],
                    "actual_ms": timings,
                    "same_neighbors": True,
                }
            )
    report["validation"] = checks
    return report


class EvidenceRetriever:
    def __init__(self, store, root):
        self.store = store
        path = model_path(root, store)
        report = json.loads(path.read_text()) if path.exists() else None
        if report and report["index_manifest"]["sha256"] != store.manifest["sha256"]:
            raise ValueError("Mixed retrieval calibration generation mismatch")
        self.planner = UnifiedPlanner(vector_report=report)
        self.calibration_sha256 = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None

    def search(self, vector, paper_ids, k, *, collection):
        # Disjoint paper partitions preserve the exact union top-k. A global
        # request runs once without a filter; no Python scan of corpus records.
        scopes = [{"paper_id": p} for p in sorted(paper_ids)] if paper_ids else [{}]
        hits, traces = {}, []
        for filters in scopes:
            run = self.planner.run(
                SemanticQuery(filters=filters, k=k),
                vector=vector,
                vectors=self.store,
                query_model=self.store.manifest["model"],
            )
            for hit in run["execution"]["hits"]:
                hits[hit["id"]] = hit
            traces.append(
                {
                    "collection": collection,
                    "filters": filters,
                    **run["explain"],
                    "execution": run["execution"],
                    "calibration_sha256": self.calibration_sha256,
                }
            )
        return sorted(hits.values(), key=lambda h: (-h["score"], h["id"]))[:k], traces
