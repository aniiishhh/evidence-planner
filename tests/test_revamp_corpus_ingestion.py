import json
from collections import Counter

import pytest

from evidence_planner.revamp import corpus_ingestion as corpus


def test_degenerate_geometry_is_detached_without_changing_text_or_source(tmp_path, monkeypatch):
    raw = {"pages": {"1": {"size": {"height": 100}}}, "tables": [], "pictures": [],
           "texts": [{"self_ref": "#/texts/0", "text": "57.1", "prov": [
               {"page_no": 1, "bbox": {"l": 1, "r": 5, "t": 20, "b": 20, "coord_origin": "BOTTOMLEFT"}}]}]}
    path = tmp_path / "original.json"
    path.write_text(json.dumps(raw))
    original = path.read_bytes()
    monkeypatch.setattr(corpus, "BASE", tmp_path / "stage")
    paper = {"paper_id": "p", "document_path": str(path), "document_sha256": corpus.sha(path)}
    changed = corpus.geometry_view(paper)
    view = corpus.read(changed["document_path"])
    assert path.read_bytes() == original
    assert view["texts"][0]["text"] == "57.1"
    assert view["texts"][0]["prov"] == []
    assert view["texts"][0]["unusable_original_provenance"] == raw["texts"][0]["prov"]
    assert changed["original_document_sha256"] == paper["document_sha256"]


def test_valid_geometry_does_not_create_a_derived_document(tmp_path):
    path = tmp_path / "raw.json"
    path.write_text(json.dumps({"texts": [], "tables": [], "pictures": []}))
    paper = {"document_path": str(path)}
    assert corpus.geometry_view(paper) is paper


def test_provider_fallback_preserves_source_schema_and_has_a_service_circuit(monkeypatch):
    calls = Counter()

    class Primary:
        def __init__(self, **kwargs): pass
        def close(self): calls["primary_closed"] += 1
        def request(self, endpoint, payload, **kwargs):
            calls["primary"] += 1
            raise RuntimeError("HTTP unavailable")

    class Fallback:
        def __init__(self, **kwargs): pass
        def close(self): calls["fallback_closed"] += 1
        def request(self, endpoint, payload, **kwargs):
            calls["fallback"] += 1
            assert payload["messages"] == ["source input"]
            assert payload["response_format"]["json_schema"]["schema"]["properties"]["contexts"]["maxItems"] == 0
            return {"served": "fallback"}

    monkeypatch.setattr(corpus, "Voyager", Primary)
    monkeypatch.setattr(corpus, "FastProvider", Fallback)
    monkeypatch.setattr(corpus.IngestionProvider, "failures", Counter())
    monkeypatch.setattr(corpus.IngestionProvider, "slow", Counter())
    payload = {"model": "qwen36-27b", "messages": ["source input"], "response_format": {
        "json_schema": {"name": "source_table_v2", "schema": {"properties": {"contexts": {}},
        "$defs": {"Quote": {"properties": {"context_id": {"enum": []}}}}}}}}
    provider = corpus.IngestionProvider()
    try:
        for _ in range(4):
            assert provider.request("chat/completions", payload) == {"served": "fallback"}
    finally:
        provider.close()
    assert calls["primary"] == 3 and calls["fallback"] == 4
    assert calls["primary_closed"] == calls["fallback_closed"] == 1
    assert payload["response_format"]["json_schema"]["schema"]["$defs"]["Quote"]["properties"]["context_id"]["enum"] == []


def test_slow_primary_is_accepted_then_bypassed_without_output_based_selection(monkeypatch):
    calls = Counter()

    class Provider:
        def __init__(self, **kwargs): pass
        def close(self): pass
        def request(self, *args, **kwargs):
            calls["primary"] += 1
            return {"elapsed_ms": 31000, "response": {"arbitrary": "unchecked source candidate"}}

    class Fast(Provider):
        def request(self, *args, **kwargs):
            calls["fallback"] += 1
            return {"elapsed_ms": 1000}

    monkeypatch.setattr(corpus, "Voyager", Provider)
    monkeypatch.setattr(corpus, "FastProvider", Fast)
    monkeypatch.setattr(corpus.IngestionProvider, "failures", Counter())
    monkeypatch.setattr(corpus.IngestionProvider, "slow", Counter())
    p = corpus.IngestionProvider()
    for _ in range(3):
        p.request("chat/completions", {"model": "gemma4-31b-it"})
    p.close()
    assert calls == {"primary": 2, "fallback": 1}


def test_changed_staging_bindings_refuse_reinterpretation_after_any_inference(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "BASE", tmp_path / "stage")
    monkeypatch.setattr(corpus, "OUT", tmp_path / "outputs")
    monkeypatch.setattr(corpus, "CODE", [])
    monkeypatch.setattr(corpus, "pinned_base", lambda: {"descriptor": {"path": str(tmp_path / "base")}})
    (tmp_path / "base").mkdir()
    (tmp_path / "base/canonical.jsonl").write_text("")
    monkeypatch.setattr(corpus, "read", lambda path: {"papers": []} if str(path).endswith("data/corpus/manifest.json")
                        else [] if str(path).endswith("artifacts/extraction-corpus.json") else {"bindings": {"old": "hash"}})
    monkeypatch.setattr(corpus, "sha", lambda path: "now")
    (corpus.BASE).mkdir()
    (corpus.BASE / "manifest.json").touch()
    (corpus.OUT / "results").mkdir(parents=True)
    (corpus.OUT / "results/one.json").write_text("{}")
    with pytest.raises(ValueError, match="Frozen ingestion changed"):
        corpus.prepare()
