"""Publish separate, nested schema-aligned mock generations with genuine embeddings."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from evidence_planner.revamp.embeddings import embed_texts
from evidence_planner.revamp.mock_evidence import generate, identity
from evidence_planner.revamp.ordered_store import EvidenceStore
from evidence_planner.revamp.publication import verify_vectors
from evidence_planner.revamp.representations import PROTOCOL, validate_records
from evidence_planner.revamp.source_adapter import digest, sha
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vectors import VectorStore


def build(size, seed, allow_embeddings=False):
    started = perf_counter()
    code = {p: sha(p) for p in [__file__.split("Group Project/")[-1],
                              "src/evidence_planner/revamp/mock_evidence.py"]}
    gid = identity(size, seed, code)
    target = Path("data/revamp/generations/mock-aligned") / gid[:24]
    descriptor = Path(f"data/revamp/mock-aligned-{seed}/{size}.json")
    descriptor.parent.mkdir(parents=True, exist_ok=True)
    if (target / "ready.json").exists():
        print(json.dumps({"size": size, "status": "already_published", "descriptor": str(descriptor)}), flush=True)
        return
    if target.exists():
        # Only our unpublished, identity-derived staging location can be rebuilt.
        shutil.rmtree(target)
    records, reps, truth = generate(size, seed)
    validate_records(records, reps)
    assert sum(r["kind"] == "measurement" for r in records) == size
    target.mkdir(parents=True, exist_ok=True)
    canonical = target / "canonical.jsonl"
    canonical.write_text("".join(json.dumps(r) + "\n" for r in records))
    atomic_json(target / "search-records.json", reps)
    atomic_json(target / "evaluation-truth.json", truth)
    print(json.dumps({"size": size, "phase": "embedding", "vectors": len(reps), "records": len(records)}), flush=True)
    matrix, anchor, provenance = embed_texts([r["content"] for r in reps],
        cache_root=f"data/cache/revamp-mocks-{seed}", allow_requests=allow_embeddings)
    stats = EvidenceStore.build(target / "rocksdb", records, reps, gid)
    atomic_json(target / "statistics.json", stats)
    VectorStore.build(target / "faiss", reps, matrix, model="qwen3-embedding-4b", source_generation=gid)
    np.save(target / "compatibility-anchor.npy", anchor, allow_pickle=False)
    atomic_json(target / "embedding-provenance.json", provenance)
    with EvidenceStore(target / "rocksdb", generation_id=gid) as store:
        verification = store.verify(records, reps)
    vectors = VectorStore(target / "faiss")
    try:
        verify_vectors(vectors, records, reps, gid)
    finally:
        vectors.close()
    bindings = code | {p: sha(p) for p in [
        "src/evidence_planner/revamp/representations.py", "src/evidence_planner/revamp/store.py",
        "src/evidence_planner/revamp/ordered_store.py", "src/evidence_planner/revamp/embeddings.py",
        "src/evidence_planner/vectors.py", "src/evidence_planner/vector_metadata.py"]}
    files = {str(p.relative_to(target)): sha(p) for p in target.rglob("*")
             if p.is_file() and "rocksdb" not in p.parts and "metadata.rocks" not in p.parts}
    manifest = {"protocol": PROTOCOL, "status": "ready", "generation_id": gid,
                "bindings": bindings, "files": files, "canonical_sha256": digest(records),
                "search_sha256": digest(reps), "embedding_contract": provenance["contract"],
                "counts": stats, "vector_count": len(reps), "verification": verification,
                "synthetic": True, "seed": seed, "measurements": size,
                "vector_labels": dict(Counter(r["label"] for r in reps)),
                "elapsed_seconds": perf_counter() - started,
                "qualification": "Generated source graph and genuine embeddings; not extracted PDFs or real scientific evidence. Evaluation truth is excluded from inference."}
    atomic_json(target / "manifest.json", manifest)
    atomic_json(target / "ready.json", {"generation_id": gid, "manifest_sha256": sha(target / "manifest.json")})
    atomic_json(descriptor, {"protocol": PROTOCOL, "status": "mock_published", "generation_id": gid,
                            "path": str(target), "synthetic": True, "manifest_sha256": sha(target / "manifest.json"),
                            "ready_sha256": sha(target / "ready.json")})
    print(json.dumps({"size": size, "status": "published", "records": len(records), "vectors": len(reps),
                      "descriptor": str(descriptor), "seconds": round(perf_counter() - started, 1)}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scales", nargs="+", type=int, default=[1000])
    p.add_argument("--seed", type=int, default=5101)
    p.add_argument("--embed", action="store_true")
    a = p.parse_args()
    for size in a.scales:
        build(size, a.seed, a.embed)
