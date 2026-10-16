from http.server import HTTPServer
from threading import Thread

import httpx
import numpy as np

from evidence_planner.datasets import synthetic
from evidence_planner.planner import CostModel
from evidence_planner.server import ExperimentAPI, make_handler
from evidence_planner.storage import Store
from evidence_planner.vectors import VectorStore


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
                assert "What would you like to know?" in client.get("/").text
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
