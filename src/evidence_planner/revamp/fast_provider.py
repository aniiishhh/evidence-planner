"""DeepSeek on the explicitly selected OpenRouter inference.net endpoint."""

import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

from evidence_planner.provider import Voyager

MODEL = "deepseek/deepseek-v4.1-flash-1017:nitro"
PROVIDER = "inference-net/fp8"
SERVED_PROVIDER = "InferenceNet"


class FastProvider(Voyager):
    """Same local validation contracts; actual model/provider retained in cached responses."""

    def __init__(self, cache="data/cache/openrouter-revamp", timeout=90):
        load_dotenv(override=False)
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("Set OPENROUTER_API_KEY in .env or the environment")
        self.client = httpx.Client(
            base_url="https://openrouter.ai/api/v1/",
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout,
        )
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)

    def request(self, endpoint, payload, *, replay=True, gateway_addons=None):
        if endpoint != "chat/completions":
            raise ValueError("FastProvider is for text/vision interpretation; embeddings remain Voyager")
        actual = json.loads(json.dumps(payload))
        actual.update(
            model=MODEL, provider={"only": [PROVIDER], "allow_fallbacks": False}, reasoning={"enabled": False}
        )
        actual.pop("reasoning_effort", None)
        # Provider supports response_format; never silently discard the source schema.
        result = super().request(endpoint, actual, replay=replay, gateway_addons=None)
        response = result["response"]
        if response.get("provider") != SERVED_PROVIDER or response.get("model") != MODEL.removesuffix(":nitro"):
            raise ValueError("OpenRouter returned an unexpected model/provider")
        return result
