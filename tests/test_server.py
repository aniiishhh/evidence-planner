from http.server import HTTPServer
from threading import Thread

import httpx
import numpy as np

from evidence_planner.datasets import synthetic
from evidence_planner.planner import CostModel
from evidence_planner.server import ExperimentAPI, make_handler
from evidence_planner.storage import Store
from evidence_planner.vectors import VectorStore


def test_source_crop_must_match_its_published_hash(tmp_path):
    import hashlib

    import pytest

    rows, entities = synthetic(seed=51, n=1000)
    path = tmp_path / "data/extracted/crop.png"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"source crop bytes")
    evidence = next(e for e in entities["evidence"] if e["id"] == rows[0].evidence_id)
    evidence.update(crop="data/extracted/crop.png", crop_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    Store.build(tmp_path / "rocks", rows, entities)
    with Store(tmp_path / "rocks") as store:
        api = ExperimentAPI({"mock": store}, CostModel([0.1] * 7), tmp_path)
        assert api.crop("mock", rows[0].id) == b"source crop bytes"
        path.write_bytes(b"changed after publication")
        with pytest.raises(ValueError, match="crop changed"):
            api.crop("mock", rows[0].id)


def test_live_api_executes_and_rejects_invalid_requests(tmp_path):
    rows, entities = synthetic(seed=51, n=1000)
    entities["reporting_group"][0].update(
        header="Success (%)", context_axes=[{"header": "Split", "text": "Test"}], table_index=7
    )
    for evidence in entities["evidence"]:
        evidence["page"] = 4
    Store.build(tmp_path / "rocks", rows, entities)
    with Store(tmp_path / "rocks") as store:
        api = ExperimentAPI(
            {"mock": store, "automatic": store},
            CostModel([0.01, 0.001, 0.004, 0.001, 0.001, 0.001, 0.001]),
            tmp_path,
        )
        server = HTTPServer(("127.0.0.1", 0), make_handler(api))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
                catalog = client.get("/api/catalog")
                assert catalog.status_code == 200
                assert catalog.json()["datasets"]["mock"]["manifest"]["rows"] == 1000
                groups = catalog.json()["datasets"]["mock"]["groups"]
                source_group = next(
                    g for g in groups if g["scope_id"] == "mock-0" and g["scope_type"] == "reporting"
                )
                assert source_group["paper_id"] == "mock-0"
                assert "Success (%) · Split: Test" in source_group["scope_label"]
                assert source_group["table_index"] == 7  # An extraction index, not a printed table number.
                automatic_groups = catalog.json()["datasets"]["automatic"]["groups"]
                assert all(g["source_page"] == 4 and "page 4" in g["scope_label"] for g in automatic_groups)
                response = client.post(
                    "/api/run",
                    json={
                        "dataset": "mock",
                        "query": {
                            "comparison_scope": "mock-0",
                            "metric_id": "success",
                            "k": 3,
                            "filters": {"modality": "vision"},
                        },
                    },
                )
                assert response.status_code == 200
                result = response.json()
                assert len(result["actual"]) == 4
                assert len(result["evidence"]) == len(result["selected_result"]["ids"])
                assert result["explain"]["selected"] in result["actual"]
                interpreted = client.post(
                    "/api/interpret",
                    json={"question": "Show the 3 highest success rates in the rare-bottom mock study."},
                )
                assert interpreted.status_code == 200
                parsed = interpreted.json()
                assert parsed["kind"] == "numerical"
                assert parsed["request"]["query"]["comparison_scope"] == "mock-1"
                assert client.post("/api/run", json=parsed["request"]).status_code == 200
                assert (
                    client.post(
                        "/api/interpret",
                        json={"question": "Show top 3 success rates.", "scope_choice": "invented"},
                    ).status_code
                    == 400
                )
                assert 'id="natural-question"' in client.get("/").text
                maximum = client.post(
                    "/api/run",
                    json={
                        "query": {
                            "comparison_scope": "mock-0",
                            "metric_id": "success",
                            "operation": "aggregate",
                            "aggregate": "max",
                        }
                    },
                )
                assert maximum.status_code == 200
                extreme = maximum.json()
                assert set(extreme["actual"]) == {"P01", "P02", "P03", "P04"}
                assert len(extreme["evidence"]) == 1
                assert (
                    extreme["evidence"][0]["observation"]["id"]
                    == extreme["selected_result"]["witness_ids"][0]
                )
                assert extreme["evidence"][0]["observation"]["value"] == extreme["selected_result"]["value"]
                assert client.post("/api/run", json={"query": {"metric_id": "success"}}).status_code == 400
                assert client.post("/api/run", content=b"x" * 70000).status_code == 400
                assert client.get("/.env").status_code == 404
                assert client.get("/api/catalog", headers={"Host": "unrelated.example"}).status_code == 403
                assert (
                    client.post(
                        "/api/run", json={}, headers={"Origin": "https://unrelated.example"}
                    ).status_code
                    == 403
                )
        finally:
            server.shutdown()
            thread.join(timeout=2)
            server.server_close()


def test_embedding_endpoint_uses_index_model_and_sanitizes_provider_errors(tmp_path):
    VectorStore.build(
        tmp_path / "vectors",
        [{"id": "a", "paper_id": "p"}],
        np.ones((1, 4), dtype="float32"),
        model="indexed-model",
        source_generation="test",
    )
    vectors = VectorStore(tmp_path / "vectors")
    calls = []

    class Provider:
        def __init__(self, **kwargs):
            pass

        def embed(self, texts, model):
            calls.append((texts, model))
            if texts == ["fail"]:
                raise httpx.ConnectError("private-provider-diagnostic")
            return np.ones((1, 4)), {"replayed": True, "elapsed_ms": 123}

        def close(self):
            calls.append("closed")

    api = ExperimentAPI({}, None, tmp_path, vectors=vectors, provider_factory=Provider)
    server = HTTPServer(("127.0.0.1", 0), make_handler(api))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
            result = client.post("/api/embed", json={"question": "planning"})
            assert result.status_code == 200
            assert result.json()["model"] == "indexed-model"
            assert result.json()["vector"] == [1.0] * 4
            assert result.json()["original_request_ms"] == 123
            assert calls[:2] == [(["planning"], "indexed-model"), "closed"]
            assert client.post("/api/embed", json={"question": ""}).status_code == 400
            assert client.post("/api/embed", json={"question": "x" * 4001}).status_code == 400
            error = client.post("/api/embed", json={"question": "fail"})
            assert error.status_code == 502 and "private-provider" not in error.text
            assert calls[-1] == "closed"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
        vectors.close()


def test_runtime_costs_require_completed_matching_evaluation(tmp_path):
    import hashlib
    import json

    import pytest

    from evidence_planner.engine import HYBRID_FEATURES
    from evidence_planner.planner import FEATURES
    from evidence_planner.server import runtime_planner

    final = tmp_path / "artifacts/evaluation/v1"
    final.mkdir(parents=True)
    assert runtime_planner(tmp_path).calibration_provenance["numerical_hybrid"] == "development"
    model = {
        "numeric": {f: 0.125 for f in FEATURES},
        "hybrid": {"feature_names": list(HYBRID_FEATURES), "weights_ms": [0.1] * 5},
    }
    payload = json.dumps(model).encode()
    (final / "models.json").write_bytes(payload)
    (final / "summary.json").write_text(
        json.dumps({"status": "complete", "model_sha256": hashlib.sha256(payload).hexdigest()})
    )
    planner = runtime_planner(tmp_path)
    assert planner.numerical.as_dict() == model["numeric"]
    assert planner.hybrid_report == model["hybrid"]
    assert planner.calibration_provenance["semantic"] == "development"
    (final / "models.json").write_bytes(payload + b" ")
    with pytest.raises(ValueError, match="does not match"):
        runtime_planner(tmp_path)


def test_runtime_vector_costs_require_completed_unchanged_ann_generation(tmp_path):
    import hashlib
    import json

    import pytest

    from evidence_planner.engine import VECTOR_FEATURES
    from evidence_planner.server import runtime_planner

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    final = tmp_path / "artifacts/evaluation/vector-v1"
    (final / "evaluation").mkdir(parents=True)
    index = tmp_path / "index"
    index.mkdir()
    (index / "hnsw.faiss").write_bytes(b"frozen-graph")
    manifest = {"sha256": "example-core", "dimension": 8, "count": 10}
    report = {
        "index_manifest": manifest,
        "feature_names": list(VECTOR_FEATURES),
        "weights_ms": [0.125] * 6,
        "ann_calibration": [],
        "results": [],
    }
    models = {"implementation": {}, "tracks": {"corpus": report}}
    (final / "models.json").write_text(json.dumps(models))
    generation = {"index": "index", "index_files_sha256": {"hnsw.faiss": digest(index / "hnsw.faiss")}}
    (final / "workloads.json").write_text(json.dumps({"tracks": {"corpus": generation}}))
    evaluation = {
        "status": "complete",
        "results": [],
        "binding": {
            "implementation": {},
            "models_sha256": digest(final / "models.json"),
            "workloads_sha256": digest(final / "workloads.json"),
        },
    }
    (final / "evaluation/corpus.json").write_text(json.dumps(evaluation))
    summary = {
        "status": "running",
        "models_sha256": digest(final / "models.json"),
        "tracks": {"corpus": {"report_sha256": digest(final / "evaluation/corpus.json")}},
    }
    (final / "summary.json").write_text(json.dumps(summary))
    assert runtime_planner(tmp_path, manifest).calibration_provenance["semantic"] == "development"
    summary["status"] = "complete"
    (final / "summary.json").write_text(json.dumps(summary))
    planner = runtime_planner(tmp_path, manifest)
    assert planner.vector_report["weights_ms"] == [0.125] * 6
    assert planner.calibration_provenance["semantic"] == "frozen-authored-text-vector-evaluation-v1"
    assert (
        runtime_planner(tmp_path, dict(manifest, sha256="another-core")).calibration_provenance["semantic"]
        == "development"
    )
    (index / "hnsw.faiss").write_bytes(b"rebuilt-graph-same-core")
    with pytest.raises(ValueError, match="ANN generation changed"):
        runtime_planner(tmp_path, manifest)


def test_api_populates_complete_numerical_cache_and_can_bypass_it(tmp_path):
    from evidence_planner.engine import UnifiedPlanner
    from evidence_planner.reuse import available, materialize
    from evidence_planner.reuse_planner import ReuseCosts, ReusePlanner

    rows, entities = synthetic(seed=1511, n=1000)
    path = tmp_path / "cache-api"
    Store.build(path, rows, entities)
    base = UnifiedPlanner(numerical=CostModel([0.01, 0.001, 0.004, 0.001, 0.001, 0.001, 0.001]))
    planner = ReusePlanner.from_base(base, ReuseCosts({"P11": [0.00001, 0], "P12": [0.000001, 0]}))
    from evidence_planner.models import Query

    q = Query(comparison_scope="mock-1", metric_id="success", filters={"modality": "vision"}, k=7)
    with Store(path) as store:
        api = ExperimentAPI({"mock": store}, base.numerical, tmp_path, planner=planner)
        request = {"query": q.model_dump(), "dataset": "mock", "all_plans": True}
        fresh = api.run(request)
        assert fresh["reuse"]["status"] == "populated_after_complete_execution"
        assert fresh["reuse"]["population_ms"] > 0
        assert fresh["request_ms"] >= fresh["reuse"]["population_ms"]
        repeated = api.run(request)
        assert repeated["selected_result"]["plan"] == "P12"
        assert repeated["reuse"]["status"] == "hit"
        assert repeated["selected_result"]["ids"] == fresh["selected_result"]["ids"]
        uncached = q.model_copy(update={"k": 9})
        api.run(dict(request, query=uncached.model_dump(), cache_result=False))
        assert not available(store, uncached, "P12")
        aggregate = q.model_copy(update={"operation": "aggregate", "aggregate": "mean"})
        materialize(store, aggregate)
        api.run(dict(request, query=aggregate.model_dump()))
        both = api.run(dict(request, query=aggregate.model_dump()))
        from evidence_planner.models import PLANS

        assert set(both["actual"]) >= {p for p, spec in PLANS.items() if spec.supports(aggregate)} | {
            "P11",
            "P12",
        }
        api.planner = ReusePlanner.from_base(base, ReuseCosts({"P11": [10000, 0], "P12": [10000, 0]}))
        bypassed = api.run(request)
        assert bypassed["reuse"]["status"] == "present_but_bypassed_by_cost"


def test_runtime_reuse_requires_complete_matching_model_and_reports(tmp_path):
    import hashlib
    import json

    import pytest

    from evidence_planner.engine import UnifiedPlanner
    from evidence_planner.reuse_planner import ReusePlanner
    from evidence_planner.server import _activate_reuse_evaluation

    final = tmp_path / "artifacts/evaluation/reuse-v1"
    (final / "evaluation").mkdir(parents=True)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    (final / "workloads.json").write_text("{}")
    model = {
        "implementation": {},
        "coefficients": {"P11": [0.02, 0.00001], "P12": [0.04, 0.00002]},
        "base_model_sha256": "base-numeric",
        "workloads_sha256": digest(final / "workloads.json"),
    }
    (final / "model.json").write_text(json.dumps(model))
    summary = {"status": "running", "model_sha256": digest(final / "model.json"), "strata": []}
    for track in ("controlled", "source_shaped"):
        for size in (10000, 50000):
            path = final / "evaluation" / f"{track}-{size}.json"
            path.write_text(
                json.dumps({"status": "complete", "binding": {"model_sha256": summary["model_sha256"]}})
            )
            summary["strata"].append({"track": track, "size": size, "report_sha256": digest(path)})
    (final / "summary.json").write_text(json.dumps(summary))
    base = UnifiedPlanner()
    base.calibration_provenance = {"model_sha256": "base-numeric"}
    assert _activate_reuse_evaluation(base, tmp_path) is base
    summary["status"] = "complete"
    (final / "summary.json").write_text(json.dumps(summary))
    assert isinstance(_activate_reuse_evaluation(base, tmp_path), ReusePlanner)
    path.write_text("{}")
    with pytest.raises(ValueError, match="report changed"):
        _activate_reuse_evaluation(base, tmp_path)


def test_source_projection_does_not_silently_replace_method_evidence(monkeypatch, tmp_path):
    import evidence_planner.server as server_module
    import evidence_planner.source_table_runtime as table_runtime

    api = ExperimentAPI({}, CostModel([0.1] * 7), tmp_path, source_tables=object())
    api._catalog = {}
    calls = []
    monkeypatch.setattr(server_module, 'interpret', lambda *args, **kwargs: {'kind':'clarify','clarification':'Method evidence is required.'})
    monkeypatch.setattr(table_runtime, 'interpret_table', lambda *args, **kwargs: calls.append(True) or {'kind':'source_table'})
    out = api.interpret({'question':'Among configurations explicitly using cross-model multi-judge relabeling, which has the highest rate? Cite the method evidence.'})
    assert out['kind'] == 'clarify' and calls == []
    assert api.interpret({'question':'What is the best score in DemoBench?'})['kind'] == 'source_table'
    assert calls == [True]
