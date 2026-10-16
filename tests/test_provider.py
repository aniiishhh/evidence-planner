import hashlib
import json

import httpx

from evidence_planner.provider import Voyager


def test_gateway_control_has_separate_cache_identity_and_safe_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("VOYAGER_API_KEY", "test-only-key")
    api = Voyager(cache=tmp_path)
    api.client.close()
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={"choices": []},
            headers={
                "x-obleth-model-variant": "named-test-model",
                "authorization": "must-not-persist",
                "set-cookie": "must-not-persist",
            },
        )

    api.client = httpx.Client(
        base_url="https://test.invalid/v1/",
        transport=httpx.MockTransport(handle),
        headers={"Authorization": "Bearer test-only-key"},
    )
    try:
        payload = {"model": "test", "messages": []}
        normal = api.request("chat/completions", payload)
        off = api.request("chat/completions", payload, gateway_addons="off")
        assert not normal["replayed"] and not off["replayed"]
        assert len(calls) == 2
        assert "x-obleth-boons" not in calls[0].headers
        assert calls[1].headers["x-obleth-boons"] == "off"
        assert api.request("chat/completions", payload)["replayed"]
        assert api.request("chat/completions", payload, gateway_addons="off")["replayed"]
        assert len(calls) == 2
        legacy_digest = hashlib.sha256(
            json.dumps([str(api.client.base_url), "chat/completions", payload], sort_keys=True).encode()
        ).hexdigest()
        assert (tmp_path / f"{legacy_digest}.json").exists()
        for path in tmp_path.glob("*.json"):
            raw = path.read_text()
            assert "must-not-persist" not in raw and "test-only-key" not in raw
            assert json.loads(raw)["gateway_headers"] == {"x-obleth-model-variant": "named-test-model"}
    finally:
        api.close()
