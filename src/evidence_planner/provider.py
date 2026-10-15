"""Voyager requests with bounded retries and credential-free content cache."""

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv


class Voyager:
    def __init__(self, cache="data/cache/voyager", timeout=90):
        load_dotenv(override=False)
        key = os.getenv("VOYAGER_API_KEY")
        if not key:
            raise ValueError("Set VOYAGER_API_KEY in .env or the environment")
        base = os.getenv("VOYAGER_BASE_URL", "https://openai.rc.asu.edu/v1").rstrip("/")
        self.client = httpx.Client(
            base_url=base + "/", headers={"Authorization": f"Bearer {key}"}, timeout=timeout
        )
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)

    def close(self):
        self.client.close()

    def request(self, endpoint, payload, *, replay=True):
        # Payload never contains credentials. Cache address includes endpoint/base/model/prompt settings.
        digest = hashlib.sha256(
            json.dumps([str(self.client.base_url), endpoint, payload], sort_keys=True).encode()
        ).hexdigest()
        target = self.cache / f"{digest}.json"
        if replay and target.exists():
            result = json.loads(target.read_text())
            return dict(result, replayed=True)
        start = time.perf_counter()
        for attempt in range(3):
            response = self.client.post(endpoint, json=payload)
            if response.status_code not in (429, 500, 502, 503, 504):
                break
            if attempt < 2:
                time.sleep(1 + attempt)
        # Do not log response bodies on errors: gateways can echo request/header data.
        if response.is_error:
            raise RuntimeError(f"Voyager {endpoint}: HTTP {response.status_code}")
        result = {
            "endpoint": endpoint,
            "request": payload,
            "response": response.json(),
            "elapsed_ms": (time.perf_counter() - start) * 1000,
            "replayed": False,
        }
        temp = target.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(target)
        return result

    def embed(self, texts, model="qwen3-embedding-4b"):
        result = self.request("embeddings", {"model": model, "input": texts})
        import numpy as np

        vectors = np.asarray(
            [d["embedding"] for d in sorted(result["response"]["data"], key=lambda d: d["index"])],
            dtype="float32",
        )
        if len(vectors) != len(texts) or vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding batch shape or values")
        return vectors, result

    def chat(self, messages, model="qwen36-35b-a3b", *, schema=None, max_tokens=800):
        payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if model.startswith(("qwen36-", "gemma4-")):
            payload["reasoning_effort"] = "none"
        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            }
        return self.request("chat/completions", payload)
