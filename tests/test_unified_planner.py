import json
from pathlib import Path

import numpy as np
import pytest

from evidence_planner.datasets import synthetic
from evidence_planner.engine import HYBRID_FEATURES, SemanticQuery, UnifiedPlanner, plan_registry
from evidence_planner.hybrid import HybridQuery, PredicateTable
from evidence_planner.models import Query
from evidence_planner.planner import CostModel
from evidence_planner.server import ExperimentAPI
from evidence_planner.storage import Store
from evidence_planner.vectors import VectorStore


def test_same_dispatcher_exact_vector_hybrid_and_numerical(tmp_path):
    rows, entities = synthetic(510, 1000)
    Store.build(tmp_path / "rocks", rows, entities)
    vectors = np.random.default_rng(31).normal(size=(40, 8)).astype("float32")
    VectorStore.build(
        tmp_path / "vectors",
        [{"id": str(i), "paper_id": str(i % 2)} for i in range(40)],
        vectors,
        model="fixture-model",
        source_generation="test",
    )
    vstore = VectorStore(tmp_path / "vectors")
    assert set(plan_registry()) == {f"P{i:02}" for i in range(1, 13)}
    costs = CostModel([0.01, 0.001, 0.004, 0.001, 0.001, 0.001, 0.001])
    planner = UnifiedPlanner(
        numerical=costs,
        hybrid_report={"feature_names": HYBRID_FEATURES, "weights_ms": [0.01, 0.005, 0.001, 0.002, 0.001]},
    )
    with Store(tmp_path / "rocks") as store:
        policy = PredicateTable.build(
            store,
            tmp_path / "policy.json",
            predicate_id="hierarchical",
            generation="g1",
            decisions={
                c["id"]: "true" if c["semantic_truth"]["hierarchical"] else "false"
                for c in entities["method_configuration"]
            },
            provenance="test-generated",
        )
        api = ExperimentAPI(
            {"mock": store}, costs, tmp_path, planner=planner, vectors=vstore, predicates={"mock": policy}
        )
        numeric = Query(comparison_scope="mock-0", metric_id="success", k=3)
        nresult = api.run({"query": numeric.model_dump()})
        assert nresult["query_kind"] == "numerical"
        hybrid = HybridQuery(numerical=numeric, predicate_id="hierarchical", policy_generation="g1")
        hresult = api.run({"query": hybrid.model_dump()})
        assert hresult["query_kind"] == "hybrid" and len(hresult["actual"]) == 4
        assert len(hresult["selected_result"]["configuration_ids"]) == len(
            set(hresult["selected_result"]["configuration_ids"])
        )
        semantic = SemanticQuery(filters={"paper_id": "1"}, k=3)
        sresult = api.run(
            {"query": semantic.model_dump(), "vector": vectors[0].tolist(), "query_model": "fixture-model"}
        )
        assert sresult["query_kind"] == "semantic"
        assert set(sresult["actual"]) == {"P05", "P06"}
        assert all(r["recall_vs_exact"] == 1 for r in sresult["actual"].values())
        assert all(r["paper_id"] == "1" for r in sresult["evidence"])
        with pytest.raises(ValueError, match="embedding model"):
            api.run({"query": semantic.model_dump(), "vector": vectors[0].tolist(), "query_model": "wrong"})
        with pytest.raises(ValueError, match="policy/generation"):
            api.run({"query": dict(hybrid.model_dump(), policy_generation="wrong")})


def test_exact_contract_excludes_ann_candidates_on_real_calibration():
    report_path = Path("artifacts/vector-benchmark.json")
    if not report_path.exists():
        pytest.skip("Optional real-index integration requires development artifacts")
    report = json.loads(report_path.read_text())
    # Core deterministic tests above run on every clean checkout; this one audits the real local artifact.
    pilot = json.loads(Path("artifacts/semantic-pilot.json").read_text())
    vectors = VectorStore(pilot["index"])
    engine = UnifiedPlanner(vector_report=report)
    explain = engine.explain(SemanticQuery(), vectors=vectors, query_model=vectors.manifest["model"])
    assert {"P05", "P06"} <= {c["plan"] for c in explain["candidates"]}
    assert all(c["exact"] for c in explain["candidates"])
    assert all(c["plan"] != "P07" for c in explain["candidates"])
    approximate = engine.explain(
        SemanticQuery(mode="approximate", minimum_mean_recall=1),
        vectors=vectors,
        query_model=vectors.manifest["model"],
    )
    assert all(c["exact"] or c["calibrated_mean_recall_at_5"] >= 1 for c in approximate["candidates"])


def test_ann_fit_cannot_use_held_out_timings_or_recall():
    import copy

    from evidence_planner.engine import VECTOR_FEATURES

    calibration = [
        {
            "query_position": i,
            "eligible": m,
            "answers": {"P07-4": {"elapsed_ms": 1 + m * 0.01, "recall_at_5": 0.8}},
        }
        for i, m in ((1, 10), (2, 50))
    ]
    report = {
        "index_manifest": {"count": 100},
        "ann_calibration": calibration,
        "results": [
            {
                "query_position": 9,
                "eligible": 90,
                "answers": {"P07-4": {"elapsed_ms": 999, "recall_at_5": 0.1}},
            }
        ],
        "feature_names": VECTOR_FEATURES,
    }
    first = UnifiedPlanner(vector_report=report)
    changed = copy.deepcopy(report)
    changed["results"][0]["answers"]["P07-4"] = {"elapsed_ms": 0.00001, "recall_at_5": 1}
    second = UnifiedPlanner(vector_report=changed)
    assert first.ann_training_source == "separate_ann_calibration"
    assert np.array_equal(first.ann_models["P07-4"][0], second.ann_models["P07-4"][0])
    assert first.ann_models["P07-4"][1] == second.ann_models["P07-4"][1] == 0.8
    changed["ann_calibration"][0]["query_position"] = 9
    with pytest.raises(ValueError, match="must be disjoint"):
        UnifiedPlanner(vector_report=changed)
