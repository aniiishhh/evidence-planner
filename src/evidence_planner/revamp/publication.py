"""Atomic M6 publication: a matched canonical/RocksDB/FAISS generation, no app activation."""

import fcntl
import json
import tempfile
from pathlib import Path

import numpy as np

from evidence_planner.revamp.embeddings import DIMENSION, MODEL, embed_texts
from evidence_planner.revamp.representations import PROTOCOL, REPRESENTATION, build_records, validate_records
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.revamp.store import EvidenceStore
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vectors import VectorStore, normalize

BASE = Path("data/revamp/searchable-pilot-v1")
ROOT = Path("data/revamp/generations/pilot-real")
INPUTS = {"sources": "data/revamp/source-context-v1/manifest.json",
          "tables": "data/revamp/reliable-tables-v2/metadata-replay.json",
          "forward_tables": "data/revamp/reliable-tables-v2/sample-run.json",
          "figures": "data/revamp/figure-ingestion-v1/manifest.json"}
CODE = ["src/evidence_planner/revamp/representations.py", "src/evidence_planner/revamp/store.py",
        "src/evidence_planner/revamp/embeddings.py", "src/evidence_planner/revamp/publication.py",
        "src/evidence_planner/vectors.py", "src/evidence_planner/vector_metadata.py",
        "src/evidence_planner/provider.py", "src/evidence_planner/text_indexing.py",
        "src/evidence_planner/revamp/source_adapter.py", "scripts/publish_revamp_pilot.py"]

# Audited transport-only migration. These exact file versions differ only in
# endpoint/served-provider configuration and documentation; historical extraction
# artifacts keep their original bindings. Any further implementation edit fails.
TRANSPORT_MIGRATION = (
    'src/evidence_planner/revamp/fast_provider.py',
    '4069d2121475645b86404f6d915eb752243e03195690e6df964ed6a0fa313522',
    '5c8258d3e8b0fd270e7a3c66f8d2a50b75e1d2fa9c9f3f77613ca7b36a03a1bf',
)


def binding_matches(path, expected):
    actual = sha(path)
    return actual == expected or (str(path), expected, actual) == TRANSPORT_MIGRATION


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Bound input changed: {path}")
    return read(path)


def inputs():
    manifests = {name: read(path) for name, path in INPUTS.items()}
    for m in manifests.values():
        for path, expected in m.get("bindings", {}).items():
            if sha(path) != expected:
                raise ValueError(f"Upstream implementation binding changed: {path}")
    packs = [checked(e["path"], e["sha256"]) for e in manifests["sources"]["packs"]]
    paper_ids = {p["paper"]["paper_id"] for p in packs}
    for p in packs:
        for path_key, hash_key in (("pdf_path", "pdf_sha256"), ("document_path", "document_sha256")):
            if sha(p["paper"][path_key]) != p["paper"][hash_key]:
                raise ValueError("Pinned PDF/document changed")
    selected = {e["region_id"]: checked(e["path"], e["sha256"]) for e in manifests["tables"]["outputs"]}
    table_bindings = {e["region_id"]: e for e in manifests["tables"]["outputs"]}
    for entry in manifests["forward_tables"]["outputs"]:
        r = checked(entry["path"], entry["sha256"])
        if r["paper_id"] in paper_ids and r.get("status") == "source_checked_candidate":
            rid = r["region_id"]
            def facts(result):
                return sorted((sorted(v["source"]["word_ids"]), v["value"]["kind"], v["value"]["raw_decimal"],
                               v["value"].get("uncertainty_token")) for v in result["accepted"])
            if facts(r) != facts(selected[rid]):
                raise ValueError("Forward/historical table facts disagree; resolve before publication")
            selected[rid] = r
            table_bindings[rid] = entry | {"region_id": rid}
    figures = [checked(e["path"], e["sha256"]) for e in manifests["figures"]["outputs"]]
    if any(r["paper_id"] not in paper_ids for r in [*selected.values(), *figures]):
        raise ValueError("Evidence outside the three-paper slice")
    bindings = {p: sha(p) for p in [*INPUTS.values(), *CODE]}
    bindings.update({e["path"]: e["sha256"] for e in table_bindings.values()})
    return packs, list(selected.values()), figures, bindings


def prepare():
    packs, tables, figures, bindings = inputs()
    canonical, representations = build_records(packs, tables, figures)
    return canonical, representations, bindings


def publish(*, allow_embeddings=False):
    BASE.mkdir(parents=True, exist_ok=True)
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    with (ROOT.parent / "publication.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A pilot publication is already running") from None
        records, reps, bindings = prepare()
        matrix, anchor, embedding = embed_texts([r["content"] for r in reps],
            cache_root="data/cache/revamp-embeddings-v1", allow_requests=allow_embeddings)
        identity = digest({"protocol": PROTOCOL, "representation": REPRESENTATION, "bindings": bindings,
                           "canonical": digest(records), "search": digest(reps), "embedding_contract": embedding["contract"],
                           "vectors_sha256": digest(matrix.tolist())})
        target = ROOT / identity[:24]
        if not target.exists():
            ROOT.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="building-", dir=ROOT) as temp:
                stage = Path(temp) / "generation"
                stage.mkdir()
                (stage / "canonical.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))
                atomic_json(stage / "search-records.json", reps)
                statistics = EvidenceStore.build(stage / "rocksdb", records, reps, identity)
                atomic_json(stage / "statistics.json", statistics)
                VectorStore.build(stage / "faiss", reps, matrix, model=MODEL, source_generation=identity)
                np.save(stage / "compatibility-anchor.npy", anchor, allow_pickle=False)
                atomic_json(stage / "embedding-provenance.json", embedding)
                with EvidenceStore(stage / "rocksdb", generation_id=identity) as store:
                    verification = store.verify(records, reps)
                vectors = VectorStore(stage / "faiss")
                try:
                    verify_vectors(vectors, records, reps, identity)
                finally:
                    vectors.close()
                # The metadata RocksDB is built by VectorStore before the whole generation is ready.
                files = {str(p.relative_to(stage)): sha(p) for p in stage.rglob("*") if p.is_file() and
                         "rocksdb" not in p.parts and "metadata.rocks" not in p.parts}
                manifest = {"protocol": PROTOCOL, "status": "ready", "generation_id": identity,
                    "bindings": bindings, "files": files, "canonical_sha256": digest(records), "search_sha256": digest(reps),
                    "embedding_contract": embedding["contract"], "embedding_anchor_sha256": sha(stage / "compatibility-anchor.npy"),
                    "counts": statistics, "vector_count": len(reps), "dimension": DIMENSION, "verification": verification,
                    "policy": {"real_papers": sorted({r["paper_id"] for r in records}), "scientific_comparison_verified": False,
                        "numerical_access": "Exact source-column table values with established units; semantic conditions remain explicit candidates.",
                        "chart_numbers": "Stored with pending attribution; excluded from numerical indexes. OCR and curve failures remain source candidates.",
                        "search_inputs": "Actual passages, source table rows, native chart labels and original figure captions; no scoring references or unchecked model narratives.",
                        "runtime_activation": "M7 pending; legacy app descriptors unchanged"}}
                atomic_json(stage / "manifest.json", manifest)
                atomic_json(stage / "ready.json", {"generation_id": identity, "manifest_sha256": sha(stage / "manifest.json")})
                stage.rename(target)
        descriptor = {"protocol": PROTOCOL, "status": "M6_published_M7_not_started", "generation_id": identity,
            "path": str(target), "ready_sha256": sha(target / "ready.json"),
            "manifest_sha256": sha(target / "manifest.json"), "embedding_activity_this_run": {
                k: embedding[k] for k in ("logical_batches", "stage_hits", "fresh_requests", "provider_replays")}}
        # Validate the published path before replacing the development descriptor. This is not app activation.
        verify_generation(descriptor)
        atomic_json(BASE / "manifest.json", descriptor)
        return descriptor


def verify_vectors(vectors, canonical, reps, identity):
    if vectors.manifest["source_generation"] != identity or vectors.manifest["model"] != MODEL or vectors.manifest["dimension"] != DIMENSION:
        raise ValueError("FAISS generation/model/dimension mismatch")
    if vectors.records != reps or vectors.flat.ntotal != len(reps) or vectors.vectors.shape != (len(reps), DIMENSION):
        raise ValueError("FAISS vector-to-record mappings differ")
    validate_records(canonical, vectors.records)
    if not np.isfinite(vectors.vectors).all() or not np.allclose(np.linalg.norm(vectors.vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Invalid vector normalization")
    reconstructed = np.empty_like(vectors.vectors)
    vectors.flat.reconstruct_n(0, len(reps), reconstructed)
    if not np.array_equal(reconstructed, vectors.vectors):
        raise ValueError("FAISS vectors differ from the saved matrix")
    for i, r in enumerate(reps):
        if vectors.record(r["id"]) != r:
            raise ValueError("Vector metadata RocksDB mapping differs")
    for field in ("paper_id", "label"):
        for value in {r[field] for r in reps}:
            if vectors.metadata.positions({field: value}) != [i for i, r in enumerate(reps) if r[field] == value]:
                raise ValueError("Vector metadata postings differ")
    # Real FAISS search versus an independent float64 matrix oracle, for each representation family.
    for label in sorted({r["label"] for r in reps}):
        pos = next(i for i, r in enumerate(reps) if r["label"] == label)
        query = normalize(vectors.vectors[pos:pos+1])[0].astype("float64")
        scores = np.asarray(vectors.vectors, dtype="float64") @ query
        expected = sorted(range(len(reps)), key=lambda i: (-float(scores[i]), reps[i]["id"]))[:5]
        got = vectors.search(vectors.vectors[pos], k=5, plan="P06")["hits"]
        if [h["id"] for h in got] != [reps[i]["id"] for i in expected]:
            raise ValueError("FAISS exact retrieval differs from matrix reference")


def verify_generation(descriptor=None):
    d = descriptor or read(BASE / "manifest.json")
    root = Path(d["path"])
    m = checked(root / "manifest.json", d["manifest_sha256"])
    ready = checked(root / "ready.json", d["ready_sha256"])
    if ready != {"generation_id": d["generation_id"], "manifest_sha256": d["manifest_sha256"]} or m["generation_id"] != d["generation_id"]:
        raise ValueError("Mismatched ready marker/generation")
    for p, expected in m["bindings"].items():
        if not binding_matches(p, expected):
            raise ValueError(f"Published implementation/input changed: {p}")
    for p, expected in m["files"].items():
        if sha(root / p) != expected:
            raise ValueError(f"Published resource changed: {p}")
    canonical = [json.loads(line) for line in (root / "canonical.jsonl").read_text().splitlines()]
    reps = read(root / "search-records.json")
    if digest(canonical) != m["canonical_sha256"] or digest(reps) != m["search_sha256"]:
        raise ValueError("Published canonical content mismatch")
    with EvidenceStore(root / "rocksdb", generation_id=d["generation_id"]) as store:
        report = store.verify(canonical, reps)
    vectors = VectorStore(root / "faiss")
    try:
        verify_vectors(vectors, canonical, reps, d["generation_id"])
    finally:
        vectors.close()
    return report
