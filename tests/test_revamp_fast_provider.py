"""Routing/response/cache contracts; no live requests."""

import httpx
import pytest

from evidence_planner.revamp.fast_provider import MODEL, FastProvider


def provider(tmp_path, handler):
    p = FastProvider.__new__(FastProvider)
    p.client = httpx.Client(base_url="https://openrouter.ai/api/v1/", transport=httpx.MockTransport(handler))
    p.cache = tmp_path
    return p


def test_model_provider_schema_and_cache_are_preserved(tmp_path):
    import json

    calls = []
    schema = {"type": "json_schema", "json_schema": {"name": "source", "schema": {"type": "object"}}}

    def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        assert payload["model"] == MODEL
        assert payload["provider"] == {"only": ["inference-net/fp8"], "allow_fallbacks": False}
        assert payload["reasoning"] == {"enabled": False}
        assert "reasoning_effort" not in payload
        assert payload["response_format"] == schema
        return httpx.Response(
            200, json={"model": MODEL.removesuffix(":nitro"), "provider": "InferenceNet", "choices": []}
        )

    p = provider(tmp_path, handler)
    payload = {"model": "qwen36-27b", "reasoning_effort": "none", "messages": [], "response_format": schema}
    try:
        assert not p.request("chat/completions", payload)["replayed"]
        assert p.request("chat/completions", payload)["replayed"]
        assert len(calls) == 1
        assert payload["model"] == "qwen36-27b"
    finally:
        p.close()


def test_unexpected_provider_is_rejected(tmp_path):
    p = provider(
        tmp_path,
        lambda _: httpx.Response(200, json={"model": MODEL.removesuffix(":nitro"), "provider": "Other"}),
    )
    try:
        with pytest.raises(ValueError, match="unexpected model/provider"):
            p.request("chat/completions", {"messages": []})
        with pytest.raises(ValueError, match="embeddings remain Voyager"):
            p.request("embeddings", {})
    finally:
        p.close()


def test_generation_accepts_only_the_exact_audited_transport_migration(monkeypatch):
    from evidence_planner.revamp import publication

    path, historical, current = publication.TRANSPORT_MIGRATION
    monkeypatch.setattr(publication, 'sha', lambda _: current)
    assert publication.binding_matches(path, historical)
    assert publication.binding_matches(path, current)
    assert not publication.binding_matches('other.py', historical)
    assert not publication.binding_matches(path, 'unrelated historical version')
    monkeypatch.setattr(publication, 'sha', lambda _: 'another implementation edit')
    assert not publication.binding_matches(path, historical)


def test_publication_keeps_older_partial_when_retry_loses_source_coverage():
    from evidence_planner.revamp.expanded_publication import coverage_rank

    older = {"accepted": [1, 2, 3], "quality": {"errors": ["unassigned_printed_quantity_words"]}}
    failed = {"accepted": [], "quality": {"errors": ["all_attempts_failed"]}}
    partial = {"accepted": [1], "quality": {"errors": ["unresolved_source_cells"]}}
    complete = {"accepted": [1, 2, 3, 4], "quality": {"errors": []}}
    assert coverage_rank(older) > coverage_rank(failed)
    assert coverage_rank(older) > coverage_rank(partial)
    assert coverage_rank(complete) > coverage_rank(older)
