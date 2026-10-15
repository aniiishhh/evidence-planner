"""Common typed planner interface across numerical, vector and hybrid queries.

All candidate costs are milliseconds. Exactness constrains candidate enumeration;
ANN quality estimates are empirical averages on a named calibration index, never
a per-query recall guarantee. A missing model is an explicit error or fallback.
"""

import json
import math
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from scipy.optimize import nnls

from .executor import execute
from .hybrid import HybridQuery, hybrid_execute
from .models import PLANS, Contract, Query
from .planner import FEATURES, CostModel, cardinality, choose

HYBRID_FEATURES = ("setup", "fetch_scans", "postings", "distinct_configuration_decisions", "topk_work")
VECTOR_FEATURES = (
    "setup",
    "subset_build_rows",
    "distance_rows",
    "returned_rows",
    "metadata_postings",
    "metadata_fetches",
)


class SemanticQuery(Contract):
    filters: dict[str, str] = Field(default_factory=dict)
    k: int = Field(default=5, ge=1, le=10000)
    mode: Literal["exact", "approximate"] = "exact"
    minimum_mean_recall: float | None = Field(default=None, ge=0, le=1)
    result_unit: Literal["chunks"] = "chunks"

    @model_validator(mode="after")
    def supported(self):
        if set(self.filters) - {"paper_id", "label"}:
            raise ValueError("Semantic filters currently support paper_id and label")
        if self.mode == "exact" and self.minimum_mean_recall is not None:
            raise ValueError("Exact queries do not use an empirical mean-recall target")
        return self


def hybrid_features(work, k):
    return np.asarray(
        [
            1,
            work["scanned"],
            work["postings"],
            work["semantic_decisions"],
            work["sorted_rows"] * math.log2(k + 1),
        ]
    )


def estimate_hybrid(store, query, table, plan, join):
    q = query.numerical
    stats = store.stats[store.group(q)]
    configs = stats["counts"]["configuration_id"]
    sem_p = sum(table.entries.get(c, {}).get("decision") == "true" for c in configs) / max(1, len(configs))
    fanout = stats["n"] / max(1, len(configs))
    _, eligible, _, posting_n = cardinality(store, q)
    if plan == "P09":
        return {
            "scanned": posting_n,
            "postings": posting_n if q.filters else 0,
            "semantic_decisions": len(configs)
            if join == "hash_semijoin"
            else min(len(configs), math.ceil(eligible / fanout)),
            "sorted_rows": math.ceil(eligible * sem_p / (fanout if query.distinct_configurations else 1)),
        }
    demand = math.ceil(q.k / max(0.001, sem_p) * (fanout if query.distinct_configurations else 1))
    _, _, prefix_n, _ = cardinality(store, q.model_copy(update={"k": demand}))
    return {
        "scanned": prefix_n,
        "postings": 0,
        "semantic_decisions": len(configs)
        if join == "hash_semijoin"
        else min(len(configs), math.ceil(q.k / max(0.001, sem_p))),
        "sorted_rows": 0,
    }


def vector_work(n, m, k, plan, filters=None):
    size = m if plan == "P05" else n
    budget = min(size, max(k + 1, 2 * k))
    demand = min(size, max(budget, math.ceil(k * n / max(1, m))))
    visited = 0
    returned = 0
    while True:
        visited += size
        returned += budget
        if plan == "P05" or budget >= demand:
            break
        budget = min(size, max(1, budget * 2))
    return [
        1,
        m if plan == "P05" else 0,
        visited,
        returned,
        m if filters and plan == "P05" else 0,
        (budget if plan == "P06" else m if len(filters or {}) > 1 else 0) if filters else 0,
    ]


def plan_registry():
    result = {pid: {"kind": "numerical", **p.model_dump()} for pid, p in PLANS.items()}
    extras = {
        "P05": ("semantic", True, ["MetadataSubset", "BuildFlat", "ExactCosine", "TieResolve"]),
        "P06": ("semantic", True, ["GlobalFlatPrefix", "PostFilter", "Expand", "TieResolve"]),
        "P07": ("semantic", False, ["HNSW", "PostFilter", "Expand"]),
        "P08": ("semantic", False, ["IVFFlat", "IDSelector", "Probe"]),
        "P09": ("hybrid", True, ["Metadata", "ConfigurationSemijoin", "SemanticPolicy", "NumericalTopK"]),
        "P10": ("hybrid", True, ["ScoreOrder", "ConfigurationSemijoin", "SemanticPolicy", "SafeStop"]),
        "P11": ("numerical", True, ["VersionedMaterializedSummary"]),
        "P12": ("numerical", True, ["VersionedFullQueryCache"]),
    }
    result.update(
        {
            pid: {"id": pid, "kind": kind, "exact": exact, "operators": ops}
            for pid, (kind, exact, ops) in extras.items()
        }
    )
    result["P08"]["exact_condition"] = (
        "Every IVF list probed, max_codes=0, exact selector and unquantized vectors"
    )
    return result


class UnifiedPlanner:
    def __init__(self, *, numerical=None, vector_report=None, hybrid_report=None):
        self.numerical = numerical
        self.vector_report = vector_report
        self.hybrid_report = hybrid_report
        self.ann_models = {}
        self.ann_training_source = "unavailable"
        if vector_report:
            calibration = vector_report.get("ann_calibration")
            if calibration is None:
                calibration = vector_report.get("results", [])
                self.ann_training_source = "legacy_in_sample_development_results"
            else:
                self.ann_training_source = "separate_ann_calibration"
                train_ids = {r.get("query_position", r.get("query_id")) for r in calibration}
                test_ids = {
                    r.get("query_position", r.get("query_id")) for r in vector_report.get("results", [])
                }
                if None in train_ids or None in test_ids or train_ids & test_ids:
                    raise ValueError(
                        "ANN calibration/evaluation query identities must be disjoint and explicit"
                    )
            n = vector_report["index_manifest"]["count"]
            for plan in ("P07", "P08"):
                for breadth in (4, 32, "all") if plan == "P08" else (4, 32):
                    key = f"{plan}-{breadth}"
                    rows = [r for r in calibration if key in r["answers"]]
                    if rows:
                        x = np.asarray(
                            [
                                [
                                    1,
                                    r["eligible"]
                                    if plan == "P08"
                                    else vector_work(n, r["eligible"], 5, "P06")[3],
                                ]
                                for r in rows
                            ]
                        )
                        y = np.asarray([r["answers"][key]["elapsed_ms"] for r in rows])
                        coeff, _ = nnls(x, y)
                        recall = sum(r["answers"][key]["recall_at_5"] for r in rows) / len(rows)
                        self.ann_models[key] = (coeff, recall)

    @classmethod
    def from_artifacts(cls, root="artifacts", *, vector_manifest=None):
        root = Path(root)

        def read(name):
            path = root / name
            return json.loads(path.read_text()) if path.exists() else None

        numeric = read("planner/cost-model.json")
        vector_reports = [
            r for r in (read("vector-corpus-benchmark.json"), read("vector-benchmark.json")) if r
        ]
        report = next(
            (
                r
                for r in vector_reports
                if vector_manifest and r["index_manifest"]["sha256"] == vector_manifest["sha256"]
            ),
            vector_reports[0] if vector_reports else None,
        )
        return cls(
            numerical=CostModel([numeric["weights_ms"][f] for f in FEATURES]) if numeric else None,
            vector_report=report,
            hybrid_report=read("hybrid-benchmark.json"),
        )

    def _prepare(self, query, *, store=None, vectors=None, predicates=None, query_model=None):
        started = perf_counter()
        if isinstance(query, Query):
            if store is None or self.numerical is None:
                raise ValueError("Numerical query requires a store and calibrated numerical costs")
            return dict(choose(store, query, self.numerical), kind="numerical"), None
        if isinstance(query, HybridQuery):
            if store is None or predicates is None or self.hybrid_report is None:
                raise ValueError(
                    "Hybrid query requires store, predicate generation and calibrated hybrid costs"
                )
            store.validate(query.numerical)
            if (
                query.predicate_id != predicates.predicate_id
                or query.policy_generation != predicates.generation
            ):
                raise ValueError("Predicate policy/generation mismatch")
            if tuple(self.hybrid_report["feature_names"]) != HYBRID_FEATURES:
                raise ValueError("Hybrid calibration features are incompatible")
            weights = np.asarray(self.hybrid_report["weights_ms"])
            candidates = []
            for plan in ("P09", "P10"):
                for join in ("index_nested_loop", "hash_semijoin"):
                    work = estimate_hybrid(store, query, predicates, plan, join)
                    candidates.append(
                        {
                            "plan": plan,
                            "join": join,
                            "exact": True,
                            "operators": plan_registry()[plan]["operators"],
                            "estimated_work": work,
                            "estimated_ms": float(hybrid_features(work, query.numerical.k) @ weights),
                        }
                    )
            selected = min(candidates, key=lambda r: r["estimated_ms"])
            return {
                "kind": "hybrid",
                "selected": selected["plan"],
                "selected_join": selected["join"],
                "candidates": candidates,
                "planning_ms": (perf_counter() - started) * 1000,
                "cost_scope": "local frozen-predicate replay; live inference excluded",
            }, None
        if not isinstance(query, SemanticQuery) or vectors is None:
            raise ValueError("Unknown query kind or missing vector index")
        if query_model != vectors.manifest["model"]:
            raise ValueError("Query embedding model does not match this vector generation")
        n, m = len(vectors.ids), vectors.metadata.estimate(query.filters)
        calibrated = (
            self.vector_report
            and tuple(self.vector_report["feature_names"]) == VECTOR_FEATURES
            and self.vector_report["index_manifest"]["dimension"] == vectors.manifest["dimension"]
        )
        if not calibrated:
            return {
                "kind": "semantic",
                "selected": "P05",
                "candidates": [{"plan": "P05", "exact": True, "estimated_ms": None}],
                "planning_ms": (perf_counter() - started) * 1000,
                "cost_scope": "explicit uncalibrated exact fallback",
                "eligible": m,
            }, None
        weights = np.asarray(self.vector_report["weights_ms"])
        candidates = [
            {
                "plan": p,
                "exact": True,
                "estimated_work": vector_work(n, m, query.k, p, query.filters),
                "estimated_ms": float(np.dot(weights, vector_work(n, m, query.k, p, query.filters))),
            }
            for p in ("P05", "P06")
        ]
        # ANN automatic selection needs quality evidence on this precise index.
        if self.vector_report["index_manifest"]["sha256"] == vectors.manifest["sha256"]:
            for plan, file in (("P07", "hnsw.faiss"), ("P08", "ivf.faiss")):
                if not (vectors.path / file).exists():
                    continue
                for breadth in (4, 32, "all") if plan == "P08" else (4, 32):
                    exhaustive = plan == "P08" and breadth == "all"
                    if query.mode == "exact" and not exhaustive:
                        continue
                    key = f"{plan}-{breadth}"
                    if key not in self.ann_models:
                        continue
                    coeff, recall = self.ann_models[key]
                    if exhaustive and recall < 1:
                        raise ValueError(
                            "Calibration contradicts exhaustive IVF exactness; investigate the index"
                        )
                    if (
                        not exhaustive
                        and query.minimum_mean_recall is not None
                        and (query.k != 5 or recall is None or recall < query.minimum_mean_recall)
                    ):
                        continue
                    # Fit measured per-operator setup and return-expansion costs, not scenario/winner labels.
                    work = [1, m if plan == "P08" else vector_work(n, m, query.k, "P06")[3]]
                    candidates.append(
                        {
                            "plan": plan,
                            "exact": exhaustive,
                            "parameters": {
                                "ef_search": 32 if exhaustive else max(16, breadth),
                                "nprobe": self.vector_report["ann_build"]["nlist"] if exhaustive else breadth,
                            },
                            "estimated_ms": float(np.dot(coeff, work)) + vectors.estimated_ann_load_ms(plan),
                            "estimated_cold_load_ms": vectors.estimated_ann_load_ms(plan),
                            "calibrated_mean_recall_at_5": recall,
                            "quality_scope": "exhaustive IVF proof"
                            if exhaustive
                            else "development average, not a per-query bound",
                        }
                    )
        selected = min(candidates, key=lambda r: r["estimated_ms"])
        return {
            "kind": "semantic",
            "selected": selected["plan"],
            "selected_parameters": selected.get("parameters", {}),
            "candidates": candidates,
            "planning_ms": (perf_counter() - started) * 1000,
            "eligible": m,
            "cost_scope": "calibrated warm search plus cold ANN load estimated from local measured flat-index read rate; query embedding separate",
            "calibration_transfer": self.vector_report["index_manifest"]["sha256"]
            != vectors.manifest["sha256"],
            "ann_training_source": self.ann_training_source,
        }, None

    def explain(self, query, **resources):
        return self._prepare(query, **resources)[0]

    def run(self, query, *, vector=None, **resources):
        start = perf_counter()
        explain, _ = self._prepare(query, **resources)
        if isinstance(query, Query):
            execution = execute(resources["store"], query, explain["selected"]).model_dump()
        elif isinstance(query, HybridQuery):
            execution = hybrid_execute(
                resources["store"],
                query,
                resources["predicates"],
                explain["selected"],
                join=explain["selected_join"],
            )
        else:
            execution = resources["vectors"].search(
                vector,
                filters=query.filters,
                k=query.k,
                plan=explain["selected"],
                mode=query.mode,
                **explain.get("selected_parameters", {}),
            )
        return {"explain": explain, "execution": execution, "elapsed_ms": (perf_counter() - start) * 1000}
