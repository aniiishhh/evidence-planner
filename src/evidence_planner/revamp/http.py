"""Small loopback-only HTTP surface for the standalone evidence engine."""

import json
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

import httpx


def make_handler(api):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, payload, mime="application/json; charset=utf-8"):
            raw = json.dumps(payload, ensure_ascii=False).encode() if mime.startswith("application/json") else payload
            self.send_response(status)
            for name, value in {"Content-Type": mime, "Content-Length": str(len(raw)),
                                "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(raw)

        def allowed(self):
            hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in hosts or origin and origin not in {f"http://{h}" for h in hosts}:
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
            elif parsed.path in {"/", "/app.js", "/style.css"}:
                name, mime = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                              "/style.css": ("style.css", "text/css")}[parsed.path]
                self.send(200, (api.asset_directory / name).read_bytes(), mime + "; charset=utf-8")
            else:
                self.send(404, {"error": "Route not found"})

        def do_POST(self):
            if not self.allowed():
                return
            if self.path not in {"/api/run", "/api/interpret"}:
                self.send(404, {"error": "Route not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Expected a JSON body of at most 64 KiB")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError("Expected a JSON object")
                endpoint = api.run if self.path == "/api/run" else api.interpret
                self.send(200, endpoint(request))
            except (ValueError, KeyError, TypeError) as error:
                self.send(400, {"error": str(error)})
            except (RuntimeError, httpx.HTTPError):
                self.send(502, {"error": "Query execution unavailable; inspect local diagnostics"})

    return Handler
