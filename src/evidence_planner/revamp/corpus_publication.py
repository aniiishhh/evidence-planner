"""Atomic publication of the expanded corpus, preserving the entire pilot graph."""

import fcntl
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np

from evidence_planner.revamp.attribute_graph import overlay
from evidence_planner.revamp.attributes import ingest as ingest_attributes
from evidence_planner.revamp.corpus_ingestion import BASE, OUT
from evidence_planner.revamp.embeddings import DIMENSION, compatible_anchor, embed_texts
from evidence_planner.revamp.ordered_store import EvidenceStore
from evidence_planner.revamp.publication import verify_generation, verify_vectors
from evidence_planner.revamp.representations import PROTOCOL, build_records, validate_records
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vectors import VectorStore


def assemble(manifest):
    if manifest["status"] != "staged":
        raise ValueError("All detected regions must finish the resumable ingestion stage")
    if len(manifest["outputs"]) != manifest["new_regions"] or len({e["region_id"] for e in manifest["outputs"]}) != manifest["new_regions"]:
        raise ValueError("Incomplete or duplicate source-region coverage")
    packs = []
    for entry in manifest["packs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Source pack changed")
        packs.append(read(entry["path"]))
    by_pid = {p["paper"]["paper_id"]: p for p in packs}
    expected_regions = {r["id"]: p["paper"]["paper_id"] for p in packs for r in p["regions"]}
    if set(expected_regions) != {e["region_id"] for e in manifest["outputs"]}:
        raise ValueError("Outputs do not cover exactly the pinned source regions")
    tables, figures, rejected = [], [], []
    candidates = defaultdict(list)
    for entry in manifest["outputs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Extraction output changed")
        result = read(entry["path"])["result"]
        if result.get("region_id") != entry["region_id"] or result.get("paper_id") != expected_regions[entry["region_id"]]:
            raise ValueError("Extraction result belongs to another source region/paper")
        table = "-table-" in entry["region_id"]
        if "context_bundle" not in result:
            rejected.append({"region_id": entry["region_id"], "reason": "no_grounded_context"})
            continue
        candidates[result["paper_id"]].append((table, result))
    for pid, group in candidates.items():
        # Validate once per paper on the normal path; isolate malformed regions
        # individually only if that paper's graph cannot be assembled.
        try:
            build_records([by_pid[pid]], [r for t, r in group if t], [r for t, r in group if not t])
            accepted = group
        except (ValueError, KeyError, IndexError):
            accepted = []
            for table, result in group:
                try:
                    build_records([by_pid[pid]], [result] if table else [], [] if table else [result])
                    accepted.append((table, result))
                except (ValueError, KeyError, IndexError) as error:
                    rejected.append({"region_id": result["region_id"], "reason": "invalid_record_graph",
                                     "error_type": type(error).__name__})
        for table, result in accepted:
            if not table and result.get("kind") in {"chart", "diagram", "screenshot", "mixed", "other"}:
                region = next(r for r in by_pid[pid]["regions"] if r["id"] == result["region_id"])
                region.update(visual_kind=result["kind"], classification_status="automatic_source_image_candidate")
            (tables if table else figures).append(result)
    records, reps = build_records(packs, tables, figures)
    if {r["paper_id"] for r in records if r["kind"] == "paper"} != set(by_pid):
        raise ValueError("A source paper disappeared during graph assembly")
    return records, reps, rejected


def source_bindings(records):
    """Bind actual source files, not only JSON containing their expected hashes."""
    paths = {}

    def bind(path, expected):
        if path in paths and paths[path] != expected:
            raise ValueError("Conflicting source-file identities")
        paths[path] = expected

    for row in records:
        data = row["data"]
        if row["kind"] == "paper":
            for name in ("pdf", "document", "crop_manifest", "original_document"):
                if data.get(name + "_path"):
                    bind(data[name + "_path"], data[name + "_sha256"])
        if row["kind"] == "anchor":
            if data.get("crop_path"):
                bind(data["crop_path"], data["crop_sha256"])
            if data.get("original_crop"):
                original = data["original_crop"]
                bind(original["crop_path"], original["crop_sha256"])
    for path, expected in paths.items():
        if sha(path) != expected:
            raise ValueError("Pinned source file changed: " + path)
    return paths


def source_attributes(records):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "attribute-stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _source_attributes(records)


def _source_attributes(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["paper_id"]].append(record)
    folder = OUT / "attributes"
    folder.mkdir(parents=True, exist_ok=True)
    outputs, ledger = [], []

    def one(pid):
        source = groups[pid]
        identity = digest({"records": digest(source), "implementation": sha("src/evidence_planner/revamp/attributes.py")})
        path = folder / (pid + ".json")
        if path.exists():
            result = read(path)
            if result["input_identity"] != identity:
                raise ValueError("Attribute inputs changed after staging")
        else:
            try:
                result = ingest_attributes(source, pid) | {"status": "checked"}
            except (ValueError, RuntimeError, KeyError, IndexError, httpx.HTTPError) as error:
                result = {"paper_id": pid, "status": "unavailable", "error_type": type(error).__name__,
                          "declarations": [], "memberships": [], "agreement": []}
            result["input_identity"] = identity
            atomic_json(path, result)
        return result, {"paper_id": pid, "path": str(path), "sha256": sha(path),
                        "status": result["status"], "declarations": len(result["declarations"]),
                        "memberships": len(result["memberships"])}

    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(one, pid) for pid in sorted(groups)]
        for future in as_completed(pending):
            result, entry = future.result()
            if result["status"] == "checked":
                outputs.append(result)
            ledger.append(entry)
            atomic_json(OUT / "attribute-progress.json", {"done": len(ledger), "total": len(groups), "outputs": ledger})
            print(json.dumps({"phase": "attributes", "done": len(ledger), "total": len(groups), **entry}), flush=True)
    additions = overlay(records, outputs)
    return additions, ledger


def publish(activate=False):
    source = read(BASE / "manifest.json")
    for path, expected in source["bindings"].items():
        if sha(path) != expected:
            raise ValueError("Frozen ingestion implementation/input changed")
    base = source["base"]["descriptor"]
    verify_generation(base)
    old_path = Path(base["path"])
    records, reps, rejected = assemble(source)
    attributes, attribute_ledger = source_attributes(records)
    records.extend(attributes)
    old_records = [json.loads(line) for line in (old_path / "canonical.jsonl").open()]
    old_reps = read(old_path / "search-records.json")
    if {r["paper_id"] for r in records} & {r["paper_id"] for r in old_records}:
        raise ValueError("New corpus would overwrite existing pilot papers")
    records = sorted([*old_records, *records], key=lambda r: r["id"])
    reps = sorted([*old_reps, *reps], key=lambda r: r["id"])
    validate_records(records, reps)
    source_files = source_bindings(records)
    if sum(r["kind"] == "paper" for r in records) != source["target_papers"]:
        raise ValueError("Published paper count differs from the pinned corpus target")
    vectors = VectorStore(old_path / "faiss")
    try:
        old_map = {r["content"]: np.array(vectors.vectors[i]) for i, r in enumerate(vectors.records)}
    finally:
        vectors.close()
    old_anchor = np.load(old_path / "compatibility-anchor.npy", allow_pickle=False)
    old_provenance = read(old_path / "embedding-provenance.json")
    missing = sorted({r["content"] for r in reps} - old_map.keys())
    if missing:
        fresh, anchor, provenance = embed_texts(missing, cache_root="data/cache/corpus-embeddings-v1", allow_requests=True)
        if provenance["contract"] != old_provenance["contract"]:
            raise ValueError("New embeddings differ from the existing pilot contract")
        compatible_anchor(old_anchor, anchor)
        old_map.update(zip(missing, fresh, strict=True))
    else:
        anchor, provenance = old_anchor, {"contract": old_provenance["contract"]}
    matrix = np.asarray([old_map[r["content"]] for r in reps], dtype="float32")
    bound_paths = [BASE / "manifest.json", *[Path(e["path"]) for e in source["packs"]],
                   *[Path(e["path"]) for e in source["outputs"]], *[Path(e["path"]) for e in attribute_ledger]]
    code = ["corpus_publication", "representations", "embeddings", "attributes", "attribute_graph", "store", "ordered_store"]
    bindings = dict(source["bindings"])
    bindings.update(source_files)
    bindings.update({str(p): sha(p) for p in bound_paths})
    bindings.update({"src/evidence_planner/revamp/"+name+".py": sha("src/evidence_planner/revamp/"+name+".py") for name in code})
    bindings[source["base"]["descriptor_path"]] = sha(source["base"]["descriptor_path"])
    identity = digest({"canonical": digest(records), "representations": digest(reps), "bindings": bindings,
                       "matrix": hashlib.sha256(matrix.tobytes()).hexdigest(), "contract": provenance["contract"]})
    root = Path("data/revamp/generations/corpus")
    root.mkdir(parents=True, exist_ok=True)
    target = root / identity[:24]
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix="building-", dir=root) as temp:
            stage = Path(temp) / "generation"
            stage.mkdir()
            with (stage / "canonical.jsonl").open("w") as handle:
                for record in records:
                    handle.write(json.dumps(record) + "\n")
            atomic_json(stage / "search-records.json", reps)
            stats = EvidenceStore.build(stage / "rocksdb", records, reps, identity)
            atomic_json(stage / "statistics.json", stats)
            VectorStore.build(stage / "faiss", reps, matrix, model="qwen3-embedding-4b", source_generation=identity)
            np.save(stage / "compatibility-anchor.npy", anchor, allow_pickle=False)
            atomic_json(stage / "embedding-provenance.json", provenance | {"reused_pilot_vectors": len(old_reps)})
            with EvidenceStore(stage / "rocksdb", generation_id=identity) as store:
                verification = store.verify(records, reps)
            vectors = VectorStore(stage / "faiss")
            try:
                verify_vectors(vectors, records, reps, identity)
            finally:
                vectors.close()
            files = {str(p.relative_to(stage)): sha(p) for p in stage.rglob("*")
                     if p.is_file() and "rocksdb" not in p.parts and "metadata.rocks" not in p.parts}
            manifest = {"protocol": PROTOCOL, "status": "ready", "generation_id": identity,
                "bindings": bindings, "files": files, "canonical_sha256": digest(records), "search_sha256": digest(reps),
                "embedding_contract": provenance["contract"], "embedding_anchor_sha256": sha(stage / "compatibility-anchor.npy"),
                "dimension": DIMENSION, "counts": stats, "vector_count": len(reps),
                "verification": verification, "rejected_graphs": rejected, "attribute_coverage": attribute_ledger,
                "coverage": {"papers": source["target_papers"], "new_papers": len(source["packs"]),
                    "new_regions_attempted": source["new_regions"], "ingestion_status_counts": dict(Counter(e["status"] for e in source["outputs"]))},
                "pilot_preservation": {"generation": base["generation_id"], "records": len(old_records),
                    "vectors": len(old_reps), "policy": "Existing canonical records and representations retained verbatim"}}
            atomic_json(stage / "manifest.json", manifest)
            atomic_json(stage / "ready.json", {"generation_id": identity, "manifest_sha256": sha(stage / "manifest.json")})
            stage.rename(target)
    descriptor = {"protocol": PROTOCOL, "status": "corpus_published", "generation_id": identity,
        "path": str(target), "manifest_sha256": sha(target / "manifest.json"), "ready_sha256": sha(target / "ready.json")}
    verify_generation(descriptor)
    atomic_json(BASE / "searchable.json", descriptor)
    if activate:
        atomic_json(Path("artifacts/revamp/active.json"), {"runtime": "grounded_relational_v2",
            "descriptor": str(BASE / "searchable.json"), "generation_id": identity,
            "manifest_sha256": descriptor["manifest_sha256"], "coverage": f"{source['target_papers']} real papers; explicit extraction limitations retained"})
    print(json.dumps({"phase": "publication", **descriptor}), flush=True)
    return descriptor
