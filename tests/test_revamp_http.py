import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx

from evidence_planner.revamp.http import make_handler


def test_standalone_dispatch_and_same_origin():
    api = SimpleNamespace(catalog=lambda: {"runtime": "standalone"}, run=lambda request: request,
                          interpret=lambda request: request,
                          asset_directory=Path(__file__).parents[1] / "src/evidence_planner/revamp/web")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(api))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
            assert client.get("/").status_code == 200
            assert client.get("/api/catalog").json()["runtime"] == "standalone"
            assert client.post("/api/run", json={"question": "test"}).json() == {"question": "test"}
            assert client.post("/api/run", json=[]).status_code == 400
            assert client.post("/api/answer", json={}).status_code == 404
            assert client.post("/api/run", json={}, headers={"Origin": "https://example.com"}).status_code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_default_cli_startup_does_not_load_legacy_dispatch():
    result = subprocess.run([str(Path('.venv/bin/python')), "-c", '''
import sys
from evidence_planner import cli
from evidence_planner.revamp import grounded_runtime
grounded_runtime.serve_evidence = lambda port: None
sys.argv = ["evidence", "serve"]
cli.main()
assert "evidence_planner.server" not in sys.modules
assert "evidence_planner.revamp.runtime" not in sys.modules
assert "evidence_planner.revamp.query" not in sys.modules
'''], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
