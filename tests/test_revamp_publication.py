"""M6 synthetic storage/provenance tests; fixtures never seed real-paper indexes."""

from copy import deepcopy
from decimal import Decimal

import numpy as np
import pytest

from evidence_planner.revamp.embeddings import DIMENSION, MODEL, compatible_anchor, embed_texts
from evidence_planner.revamp.representations import validate_records
from evidence_planner.revamp.source_adapter import digest, sha
from evidence_planner.revamp.store import EvidenceStore, coefficient


@pytest.fixture
def dataset():
    values = ["-2.50", "0", "0.00000000000000000000000000001", "1.00000000000000000000000000001", "1", "100"]
    def entity(kind, key, data, parents=()):
        return {"id": key, "kind": kind, "paper_id": "p", "data": data, "parent_ids": list(parents), "anchor_ids": []}
    records = [entity("paper", "paper:p", {}), entity("region", "region:r", {}, ["paper:p"]),
               entity("row", "row:r", {}, ["region:r"]), entity("configuration", "configuration:c", {}, ["region:r"]),
               entity("source_page", "source_page:p:1", {"words": [{"id": f"w{i}", "text": v} for i, v in enumerate(values)]}, ["paper:p"])]
    for i, value in enumerate(values):
        data = {"source_numeric_eligible": True, "value": {"kind": "printed", "raw_decimal": value, "unit": "percent"},
                "source": {"word_ids": [f"w{i}"]}, "group_id": "g", "row_id": "row:r", "region_id": "region:r",
                "configuration_id": "configuration:c"}
        records.append(entity("measurement", f"measurement:{i}", data, ["row:r", "region:r", "configuration:c"]))
    text = "Synthetic storage fixture, never a paper claim."
    reps = [{"id": "search:row:r:0", "parent_id": "row:r", "paper_id": "p", "label": "table_row",
             "content": text, "content_sha256": digest(text), "record_refs": ["row:r", "region:r"]}]
    return sorted(records, key=lambda r: r["id"]), reps


def test_exact_decimal_coverings_postings_and_roundtrip(tmp_path, dataset):
    records, reps = dataset
    EvidenceStore.build(tmp_path / "db", records, reps, "generation")
    with EvidenceStore(tmp_path / "db", generation_id="generation") as store:
        assert store.verify(records, reps)["numeric_groups"] == 1
        ascending = [Decimal(r["value"]) for r in store.ordered("g")]
        assert ascending == sorted(ascending)
        assert len(set(ascending)) == 6
        assert store.ordered("g", direction="higher", limit=1)[0]["value"] == "100"
        assert "measurement:0" in store.posting("region_id", "region:r")
        with pytest.raises(KeyError):
            store.get("missing")
    with pytest.raises(ValueError, match="Wrong RocksDB"):
        EvidenceStore(tmp_path / "db", generation_id="other")
    with pytest.raises(FileExistsError):
        EvidenceStore.build(tmp_path / "db", records, reps, "generation")


def test_coefficient_avoids_decimal_context_rounding():
    assert coefficient("1.00000000000000000000000000001", -29) == 100000000000000000000000000001
    assert coefficient("-0.025", -3) == -25
    with pytest.raises(ValueError):
        coefficient("0.001", -2)


@pytest.mark.parametrize("mutation", ["foreign_key", "paper", "word", "vector", "duplicate", "unsafe_unit"])
def test_invalid_graph_cannot_build(tmp_path, dataset, mutation):
    records, reps = deepcopy(dataset)
    measurement = next(r for r in records if r["kind"] == "measurement")
    if mutation == "foreign_key":
        measurement["data"]["row_id"] = "row:missing"
    elif mutation == "paper":
        measurement["paper_id"] = "other"
    elif mutation == "word":
        measurement["data"]["source"]["word_ids"] = ["invented"]
    elif mutation == "vector":
        reps[0]["record_refs"].append("missing")
    elif mutation == "duplicate":
        records.append(records[0])
    else:
        measurement["data"]["value"]["unit"] = None
    with pytest.raises(ValueError):
        EvidenceStore.build(tmp_path / "db", records, reps, "bad")
    assert not (tmp_path / "db").exists()


def test_blocked_facts_retained_outside_numeric_index(tmp_path, dataset):
    records, reps = deepcopy(dataset)
    for r in records:
        if r["kind"] == "measurement":
            r["data"]["source_numeric_eligible"] = False
    EvidenceStore.build(tmp_path / "db", records, reps, "g")
    with EvidenceStore(tmp_path / "db") as store:
        assert len(store.records("measurement")) == 6
        assert not store.stats["numeric_groups"] and not store.ordered("g")


def test_unverified_narrative_not_allowed_to_substitute_parent(dataset):
    records, reps = deepcopy(dataset)
    reps[0]["content"] = "changed"
    with pytest.raises(ValueError, match="embedding input"):
        validate_records(records, reps)


class FakeProvider:
    calls = 0

    def __init__(self, **kwargs):
        pass

    def close(self):
        pass

    def embed(self, texts, model):
        type(self).calls += 1
        vectors = np.zeros((len(texts), DIMENSION), dtype="float32")
        for i, text in enumerate(texts):
            vectors[i, 0] = 1
            vectors[i, 1] = int(digest(text)[:4], 16)/65536
        return vectors, {"response": {"model": MODEL}, "elapsed_ms": 1, "replayed": False}


def test_embedding_dedup_resume_and_corruption_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("VOYAGER_BASE_URL", "https://test.invalid/v1")
    FakeProvider.calls = 0
    texts = ["a", "b", "a"]
    first, _, info = embed_texts(texts, cache_root=tmp_path, allow_requests=True, provider_factory=FakeProvider)
    assert FakeProvider.calls == 1 and info["distinct_texts"] == 2 and np.array_equal(first[0], first[2])
    second, _, info = embed_texts(texts, cache_root=tmp_path, provider_factory=FakeProvider)
    assert FakeProvider.calls == 1 and info["stage_hits"] == 1 and np.array_equal(first, second)
    path = next(tmp_path.glob("*.npy"))
    path.write_bytes(path.read_bytes()+b"corruption")
    with pytest.raises(ValueError, match="Corrupt"):
        embed_texts(texts, cache_root=tmp_path, provider_factory=FakeProvider)


def test_offline_embedding_never_calls_provider(tmp_path):
    FakeProvider.calls = 0
    with pytest.raises(FileNotFoundError):
        embed_texts(["uncached"], cache_root=tmp_path, provider_factory=FakeProvider)
    assert FakeProvider.calls == 0


def test_anchor_rejects_changed_embedding_space():
    a, b = np.zeros(DIMENSION), np.zeros(DIMENSION)
    a[0], b[1] = 1, 1
    with pytest.raises(ValueError, match="changed representation"):
        compatible_anchor(a, b)


def test_atomic_publication_and_tamper_rejection(tmp_path, monkeypatch, dataset):
    from evidence_planner.revamp import publication as p
    records, reps = dataset
    source = tmp_path / "source.json"
    source.write_text("{}")
    monkeypatch.setattr(p, "BASE", tmp_path / "descriptor")
    monkeypatch.setattr(p, "ROOT", tmp_path / "generations" / "pilot")
    monkeypatch.setattr(p, "prepare", lambda: (records, reps, {str(source): sha(source)}))
    matrix = np.zeros((len(reps), DIMENSION), dtype="float32")
    matrix[:, 0] = 1
    monkeypatch.setattr(p, "embed_texts", lambda *a, **k: (matrix, matrix[0], {
        "contract": {"test_only": True}, "logical_batches": 1, "stage_hits": 1, "fresh_requests": 0, "provider_replays": 0}))
    original = p.verify_vectors
    def fail(*args):
        raise ValueError("injected verification failure")
    monkeypatch.setattr(p, "verify_vectors", fail)
    with pytest.raises(ValueError, match="injected"):
        p.publish()
    assert not (p.BASE / "manifest.json").exists()
    assert not list(p.ROOT.glob("*/ready.json"))
    monkeypatch.setattr(p, "verify_vectors", original)
    descriptor = p.publish()
    assert p.verify_generation(descriptor)["search_records"] == 1
    manifest = p.read(p.BASE / "manifest.json")
    assert manifest["generation_id"] == descriptor["generation_id"]
    (p.Path(descriptor["path"]) / "search-records.json").write_text("[]")
    with pytest.raises(ValueError, match="resource changed"):
        p.verify_generation(descriptor)
