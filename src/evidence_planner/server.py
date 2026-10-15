"""Local read-only experiment API. Planner/executor run on every request.

The optional web interface uses these endpoints; no inference or credentials are
exposed by this server. Bind to loopback and accept only same-origin requests.
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter
from typing import Literal
from urllib.parse import parse_qs, unquote, urlparse

from pydantic import ValidationError

from .executor import execute
from .models import PLANS, Contract, Query
from .planner import CostModel, choose
from .storage import Store, prefix, segment


class RunRequest(Contract):
    dataset: Literal["mock", "fixture", "automatic"] = "mock"
    query: Query
    all_plans: bool = True


class ExperimentAPI:
    def __init__(self, stores, model, root):
        self.stores, self.model, self.root = stores, model, Path(root).resolve()

    def catalog(self):
        datasets = {}
        for name, store in self.stores.items():
            groups = []
            for key, stats in store.stats.items():
                kind, scope, metric = [unquote(p) for p in key.rstrip("/").split("/")]
                groups.append(
                    {
                        "scope_type": kind,
                        "scope_id": scope,
                        "metric_id": metric,
                        "rows": stats["n"],
                        "modalities": stats["counts"]["modality"],
                    }
                )
            datasets[name] = {"groups": groups, "manifest": json.loads(store.db[b"meta/manifest"])}
        manifest = self.root / "data/corpus/manifest.json"
        papers = json.loads(manifest.read_text())["papers"] if manifest.exists() else []
        return {
            "datasets": datasets,
            "plans": {k: v.model_dump() for k, v in PLANS.items()},
            "papers": [
                {k: p.get(k) for k in ("paper_id", "title", "topic", "pages", "split", "abstract_url")}
                for p in papers
            ],
            "qualification": "Live single-request local measurements. Curated synthetic regimes; extraction/source truth and final held-out evaluation remain separate.",
        }

    def run(self, request):
        start = perf_counter()
        request = RunRequest.model_validate(request)
        if request.dataset not in self.stores:
            raise ValueError("Dataset generation has not been built")
        store, q = self.stores[request.dataset], request.query
        explain = choose(store, q, self.model)
        selected = execute(store, q, explain["selected"])
        actual = {selected.plan: selected.model_dump()}
        if request.all_plans:
            for p, spec in PLANS.items():
                if p != selected.plan and q.operation in spec.operations:
                    r = execute(store, q, p)
                    if r.ids != selected.ids or r.value != selected.value:
                        raise RuntimeError("Plan disagreement: no answer may be displayed")
                    actual[p] = r.model_dump()
        hydration_start = perf_counter()
        evidence = []
        for oid in selected.ids:
            row = json.loads(store.get(oid))
            config = json.loads(
                store.db[prefix("entity", "method_configuration") + segment(row["configuration_id"])]
            )
            source = json.loads(store.db[prefix("entity", "evidence") + segment(row["evidence_id"])])
            evidence.append({"observation": row, "configuration": config, "source": source})
        hydration_ms = (perf_counter() - hydration_start) * 1000
        stats = store.stats[store.group(q)]
        histogram = [
            {"n": b["n"], "matches": {f: b["counts"][f].get(v, 0) for f, v in q.filters.items()}}
            for b in stats["rank_bins"]
        ]
        return {
            "query": q.model_dump(),
            "explain": explain,
            "actual": actual,
            "evidence": evidence,
            "selected_result": selected.model_dump(),
            "hydration_ms": hydration_ms,
            "request_ms": (perf_counter() - start) * 1000,
            "rank_histogram": histogram,
            "qualification": "Same query executed over the selected stored generation. Timings are single warm-process observations, not robust benchmark medians. Bytes read count payloads, not disk I/O.",
        }

    def crop(self, dataset, observation_id):
        if dataset not in self.stores:
            raise ValueError("Unknown dataset")
        store = self.stores[dataset]
        row = json.loads(store.get(observation_id))
        evidence = json.loads(store.db[prefix("entity", "evidence") + segment(row["evidence_id"])])
        if "crop" not in evidence:
            raise ValueError("No automatic crop available for this evidence")
        path = (self.root / evidence["crop"]).resolve()
        if not path.is_relative_to(self.root / "data/extracted") or path.suffix != ".png":
            raise ValueError("Invalid evidence crop location")
        return path.read_bytes()


def make_handler(api):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, payload, mime="application/json; charset=utf-8"):
            raw = (
                json.dumps(payload, ensure_ascii=False).encode()
                if mime.startswith("application/json")
                else payload
            )
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def allowed(self):
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if (
                self.headers.get("Host") not in hosts
                or origin
                and origin not in {f"http://{h}" for h in hosts}
            ):
                self.send(403, {"error": "Same-origin loopback access required"})
                return False
            return True

        def do_GET(self):
            if not self.allowed():
                return
            parsed = urlparse(self.path)
            if parsed.path == "/api/catalog":
                self.send(200, api.catalog())
            elif parsed.path == "/api/crop":
                params = parse_qs(parsed.query)
                try:
                    self.send(200, api.crop(params["dataset"][0], params["id"][0]), "image/png")
                except (KeyError, ValueError, OSError):
                    self.send(404, {"error": "Evidence crop unavailable"})
            elif parsed.path in ("/", "/app.js", "/style.css"):
                name = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}[parsed.path]
                path = Path(__file__).parent / "web" / name
                if path.exists():
                    mime = {
                        "index.html": "text/html; charset=utf-8",
                        "app.js": "text/javascript; charset=utf-8",
                        "style.css": "text/css; charset=utf-8",
                    }[name]
                    self.send(200, path.read_bytes(), mime)
                else:
                    self.send(
                        200, {"status": "API ready", "catalog": "/api/catalog", "query": "POST /api/run"}
                    )
            else:
                self.send(404, {"error": "Route not found"})

        def do_POST(self):
            if not self.allowed():
                return
            if self.path != "/api/run":
                self.send(404, {"error": "Route not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Expected a JSON body of at most 64 KiB")
                request = json.loads(self.rfile.read(size))
                self.send(200, api.run(request))
            except (ValueError, ValidationError, KeyError) as e:
                self.send(400, {"error": str(e)})
            except RuntimeError:
                self.send(500, {"error": "Executor disagreement; inspect local diagnostics"})

    return Handler


def serve(port=8765):
    root = Path.cwd()
    from .planner import FEATURES

    weights = json.loads((root / "artifacts/planner/cost-model.json").read_text())["weights_ms"]
    stores = {}
    candidates = {"fixture": root / "data/indexes/pilot-v2", "mock": root / "data/indexes/mock-v2-911"}
    automatic = root / "artifacts/automatic-pilot.json"
    if automatic.exists():
        candidates["automatic"] = root / json.loads(automatic.read_text())["index"]
    try:
        for name, path in candidates.items():
            if path.exists():
                stores[name] = Store(path)
        api = ExperimentAPI(stores, CostModel([weights[f] for f in FEATURES]), root)
        server = HTTPServer(("127.0.0.1", port), make_handler(api))
        print(f"Evidence planner: http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
    finally:
        for store in stores.values():
            store.close()
