from http.server import HTTPServer
from threading import Thread

import httpx

from evidence_planner.datasets import synthetic
from evidence_planner.planner import CostModel
from evidence_planner.server import ExperimentAPI, make_handler
from evidence_planner.storage import Store


def test_live_api_executes_and_rejects_invalid_requests(tmp_path):
    rows, entities = synthetic(seed=51, n=1000)
    Store.build(tmp_path / "rocks", rows, entities)
    with Store(tmp_path / "rocks") as store:
        api = ExperimentAPI(
            {"mock": store}, CostModel([0.01, 0.001, 0.004, 0.001, 0.001, 0.001, 0.001]), tmp_path
        )
        server = HTTPServer(("127.0.0.1", 0), make_handler(api))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
                catalog = client.get("/api/catalog")
                assert catalog.status_code == 200
                assert catalog.json()["datasets"]["mock"]["manifest"]["rows"] == 1000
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
