"""Rebuild table-derived entities consistently while preserving published source overlays."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from evidence_planner.revamp.embeddings import compatible_anchor, embed_texts
from evidence_planner.revamp.ordered_store import EvidenceStore
from evidence_planner.revamp.publication import verify_generation, verify_vectors
from evidence_planner.revamp.representations import build_records, validate_records
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.revamp.unit_publication import raw_values, validate_proofs
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vectors import VectorStore

OVERLAYS = {
    "chart_relation",
    "chart_relation_coverage",
    "attribute",
    "attribute_declaration",
    "attribute_membership",
}


def publish(stage_path, *, embed=False, activate=False):
    stage_path = Path(stage_path)
    staged = read(stage_path)
    for path, expected in staged["bindings"].items():
        if sha(path) != expected:
            raise ValueError("Table refresh implementation/source changed")
    base = read(staged["base_descriptor"])
    verify_generation(base)
    old_path = Path(base["path"])
    old_manifest = read(old_path / "manifest.json")
    originals = [json.loads(line) for line in (old_path / "canonical.jsonl").open()]
    packs = {}
    for entry in staged["packs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Source pack changed")
        packs[entry["paper_id"]] = read(entry["path"])
    corrections = {}
    for entry in staged["outputs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Refreshed table changed")
        table = read(entry["path"])
        validate_proofs(packs[table["paper_id"]], table)
        corrections[table["region_id"]] = table
    tables, figures = [], []
    for record in originals:
        if record["kind"] == "table_extraction":
            table = corrections.get(record["data"]["region_id"], record["data"])
            if raw_values(table) != raw_values(record["data"]):
                raise ValueError("A table refresh changed original numerical data")
            tables.append(table)
        elif record["kind"] == "figure":
            figures.append(record["data"])
    records, reps = build_records(list(packs.values()), tables, figures)
    kinds = {r["kind"] for r in records}
    if {r["kind"] for r in originals} - kinds - OVERLAYS:
        raise ValueError("Unknown published overlay type; explicit preservation is required")
    records = sorted([*records, *(r for r in originals if r["kind"] in OVERLAYS)], key=lambda r: r["id"])
    preserved = {r["id"] for r in originals if r["kind"] in OVERLAYS}
    reps = sorted(
        [*reps, *(r for r in read(old_path / "search-records.json") if r["parent_id"] in preserved)],
        key=lambda r: r["id"],
    )
    validate_records(records, reps)
    vectors = VectorStore(old_path / "faiss")
    try:
        mapping = {r["content"]: np.array(vectors.vectors[i]) for i, r in enumerate(vectors.records)}
    finally:
        vectors.close()
    missing = sorted({r["content"] for r in reps} - mapping.keys())
    provenance = read(old_path / "embedding-provenance.json")
    anchor = np.load(old_path / "compatibility-anchor.npy", allow_pickle=False)
    if missing:
        matrix_new, anchor_new, fresh = embed_texts(
            missing, cache_root="data/cache/composite-unit-embeddings-v2", allow_requests=embed
        )
        compatible_anchor(anchor, anchor_new)
        if provenance["contract"] != fresh["contract"]:
            raise ValueError("Changed table embeddings differ from existing embeddings")
        mapping.update(zip(missing, matrix_new, strict=True))
        provenance = fresh
    matrix = np.asarray([mapping[r["content"]] for r in reps], dtype="float32")
    bindings = {
        **old_manifest["bindings"],
        **staged["bindings"],
        str(stage_path): sha(stage_path),
        **{e["path"]: e["sha256"] for e in [*staged["packs"], *staged["outputs"]]},
    }
    gid = digest(
        {
            "bindings": bindings,
            "canonical": digest(records),
            "search": digest(reps),
            "matrix": hashlib.sha256(matrix.tobytes()).hexdigest(),
            "contract": provenance["contract"],
        }
    )
    root = Path("data/revamp/generations/pilot-expanded")
    target = root / gid[:24]
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix="refresh-building-", dir=root) as temp:
            path = Path(temp) / "generation"
            path.mkdir()
            (path / "canonical.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            atomic_json(path / "search-records.json", reps)
            stats = EvidenceStore.build(path / "rocksdb", records, reps, gid)
            atomic_json(path / "statistics.json", stats)
            VectorStore.build(path / "faiss", reps, matrix, model="qwen3-embedding-4b", source_generation=gid)
            np.save(path / "compatibility-anchor.npy", anchor, allow_pickle=False)
            atomic_json(
                path / "embedding-provenance.json",
                provenance
                | {
                    "refresh_changed_inputs": len(missing),
                    "refresh_reused_inputs": sum(r["content"] not in missing for r in reps),
                },
            )
            with EvidenceStore(path / "rocksdb", generation_id=gid) as store:
                verification = store.verify(records, reps)
            vectors = VectorStore(path / "faiss")
            try:
                verify_vectors(vectors, records, reps, gid)
            finally:
                vectors.close()
            files = {
                str(p.relative_to(path)): sha(p)
                for p in path.rglob("*")
                if p.is_file() and "rocksdb" not in p.parts and "metadata.rocks" not in p.parts
            }
            manifest = {
                **old_manifest,
                "generation_id": gid,
                "bindings": bindings,
                "files": files,
                "canonical_sha256": digest(records),
                "search_sha256": digest(reps),
                "counts": stats,
                "vector_count": len(reps),
                "verification": verification,
                "table_refresh": staged["counts"]
                | {"raw_values_unchanged": True, "preserved_overlay_records": len(preserved)},
            }
            atomic_json(path / "manifest.json", manifest)
            atomic_json(
                path / "ready.json", {"generation_id": gid, "manifest_sha256": sha(path / "manifest.json")}
            )
            path.rename(target)
    descriptor = {
        "protocol": base["protocol"],
        "status": "table_refresh_published",
        "generation_id": gid,
        "path": str(target),
        "manifest_sha256": sha(target / "manifest.json"),
        "ready_sha256": sha(target / "ready.json"),
    }
    verify_generation(descriptor)
    descriptor_path = str(stage_path.parent / "searchable.json")
    atomic_json(descriptor_path, descriptor)
    if activate:
        atomic_json(
            Path("artifacts/revamp/active.json"),
            {
                "runtime": "grounded_relational_v2",
                "descriptor": descriptor_path,
                "generation_id": gid,
                "manifest_sha256": descriptor["manifest_sha256"],
                "coverage": "15 real papers; source attributes retained; literal units separated from population annotations",
            },
        )
    return descriptor
