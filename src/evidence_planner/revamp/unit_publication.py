"""Source-backed unit correction over the complete active corpus, with atomic publication."""

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from evidence_planner.revamp.embeddings import compatible_anchor, embed_texts
from evidence_planner.revamp.expansion import atomic_json
from evidence_planner.revamp.ordered_store import EvidenceStore
from evidence_planner.revamp.publication import verify_generation, verify_vectors
from evidence_planner.revamp.representations import build_records, validate_records
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.revamp.unit_normalization import PROTOCOL, definitions, normalize_table
from evidence_planner.vectors import VectorStore

BASE = Path("data/revamp/source-units-v1")
CODE = ["src/evidence_planner/revamp/unit_normalization.py",
        "src/evidence_planner/revamp/unit_publication.py", "scripts/publish_source_units.py"]


def validate_proofs(pack, table):
    """Bind every cited definition and header word to pinned, same-paper source."""
    texts = {t["id"]: t for t in pack["text_items"]}
    words = {w["id"]: w for page in pack["words_by_page"].values() for w in page}
    for fact in table["accepted"]:
        resolution = fact.get("unit_resolution")
        if not resolution:
            continue
        for proof in resolution["proof"]:
            if "source_text_id" in proof:
                item = texts[proof["source_text_id"]]
                text = item.get("text") if proof["source_field"] == "text" else item["raw_item"]["text"]
                start, end = proof["char_span"]
                if text[start:end] != proof["quote"] or proof["anchor_ids"] != item.get("anchor_ids", []):
                    raise ValueError("Unit proof does not match pinned text")
                if proof.get("label_char_span"):
                    start, end = proof["label_char_span"]
                    if text[start:end] != proof["label_quote"]:
                        raise ValueError("Metric label proof changed")
            else:
                source = proof["source"]
                selected = [words[wid] for wid in source["word_ids"]]
                if source["text"] != " ".join(w["text"] for w in selected):
                    raise ValueError("Unit header quote differs from pinned words")
                if source["boxes"] != [w["bbox_pdf_top_left"] for w in selected]:
                    raise ValueError("Unit header boxes differ from pinned words")


def raw_values(table):
    return {f["id"]: {k: v for k, v in f["value"].items()
                       if k not in {"unit", "normalized_unit", "normalized_decimal", "factor"}}
            for f in table["accepted"]}


def stage(base_descriptor="data/revamp/bar-relations-v1/searchable.json"):
    base = read(base_descriptor)
    verify_generation(base)
    records = [json.loads(line) for line in (Path(base["path"]) / "canonical.jsonl").open()]
    source_path = "data/revamp/full-pilot-v5/manifest.json"
    source = read(source_path)
    packs = {}
    for entry in source["packs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Pinned source pack changed")
        pack = read(entry["path"])
        packs[entry["paper_id"]] = pack
    declarations = {pid: definitions(pack) for pid, pack in packs.items()}
    outputs, ledger, methods = [], [], Counter()
    for record in records:
        if record["kind"] != "table_extraction":
            continue
        table = record["data"]
        result, changes = normalize_table(packs[record["paper_id"]], table, declarations[record["paper_id"]])
        if raw_values(table) != raw_values(result):
            raise ValueError("Unit normalization changed a raw value")
        validate_proofs(packs[record["paper_id"]], result)
        if changes:
            path = BASE / "tables" / (table["region_id"] + ".json")
            atomic_json(path, result)
            outputs.append({"region_id": table["region_id"], "path": str(path), "sha256": sha(path), "changes": len(changes)})
            ledger.extend({"region_id": table["region_id"], **change} for change in changes)
            methods.update(change["method"] for change in changes)
    report = {"protocol": PROTOCOL, "base_descriptor": base_descriptor, "base_generation": base["generation_id"],
              "bindings": {p: sha(p) for p in [base_descriptor, source_path, *CODE]},
              "packs": source["packs"], "outputs": outputs, "definitions": declarations, "ledger": ledger,
              "counts": {"tables_examined": sum(r["kind"] == "table_extraction" for r in records),
                         "tables_changed": len(outputs), "cells_changed": len(ledger), "methods": dict(methods)},
              "raw_values_unchanged": True}
    atomic_json(BASE / "stage.json", report)
    return report


def publish(*, embed=False, activate=False):
    stage_path = BASE / "stage.json"
    staged = read(stage_path)
    for path, expected in staged["bindings"].items():
        if sha(path) != expected:
            raise ValueError("Unit correction implementation or base changed")
    base = read(staged["base_descriptor"])
    verify_generation(base)
    old_path = Path(base["path"])
    old_manifest = read(old_path / "manifest.json")
    old_records = [json.loads(line) for line in (old_path / "canonical.jsonl").open()]
    packs, corrections = [], {}
    for entry in staged["packs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Source pack changed")
        packs.append(read(entry["path"]))
    by_paper = {p["paper"]["paper_id"]: p for p in packs}
    for entry in staged["outputs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Staged unit result changed")
        table = read(entry["path"])
        validate_proofs(by_paper[table["paper_id"]], table)
        corrections[entry["region_id"]] = table
    tables = [corrections.get(r["data"]["region_id"], r["data"]) for r in old_records if r["kind"] == "table_extraction"]
    figures = [r["data"] for r in old_records if r["kind"] == "figure"]
    for r in old_records:
        if r["kind"] == "table_extraction" and r["data"]["region_id"] in corrections:
            if raw_values(r["data"]) != raw_values(corrections[r["data"]["region_id"]]):
                raise ValueError("Staged raw values differ from published source")
    records, reps = build_records(packs, tables, figures)
    # Qualitative geometry records reference unchanged figure/region source IDs.
    preserved = {r["id"] for r in old_records if r["kind"] in {"chart_relation", "chart_relation_coverage"}}
    records = sorted([*records, *(r for r in old_records if r["id"] in preserved)], key=lambda r: r["id"])
    reps = sorted([*reps, *(r for r in read(old_path / "search-records.json") if r["parent_id"] in preserved)], key=lambda r: r["id"])
    validate_records(records, reps)
    old_vectors = VectorStore(old_path / "faiss")
    try:
        mapping = {r["content"]: np.array(old_vectors.vectors[i]) for i, r in enumerate(old_vectors.records)}
    finally:
        old_vectors.close()
    provenance = read(old_path / "embedding-provenance.json")
    anchor = np.load(old_path / "compatibility-anchor.npy", allow_pickle=False)
    missing = sorted({r["content"] for r in reps} - mapping.keys())
    if missing:
        fresh, new_anchor, provenance_new = embed_texts(missing, cache_root="data/cache/revamp-unit-embeddings-v1", allow_requests=embed)
        compatible_anchor(anchor, new_anchor)
        if provenance_new["contract"] != provenance["contract"]:
            raise ValueError("Corrected and original embeddings differ")
        mapping.update(zip(missing, fresh, strict=True))
        provenance = provenance_new
    provenance = provenance | {"reused_representation_count": sum(r["content"] not in missing for r in reps),
                               "changed_embedding_inputs": len(missing)}
    matrix = np.asarray([mapping[r["content"]] for r in reps], dtype="float32")
    bindings = {**old_manifest["bindings"], **staged["bindings"], str(stage_path): sha(stage_path),
                **{e["path"]: e["sha256"] for e in [*staged["outputs"], *staged["packs"]]}}
    gid = digest({"bindings": bindings, "canonical": digest(records), "search": digest(reps),
                  "matrix": hashlib.sha256(matrix.tobytes()).hexdigest(), "contract": provenance["contract"]})
    root = Path("data/revamp/generations/pilot-expanded")
    target = root / gid[:24]
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix="unit-building-", dir=root) as temp:
            path = Path(temp) / "generation"
            path.mkdir()
            (path / "canonical.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            atomic_json(path / "search-records.json", reps)
            stats = EvidenceStore.build(path / "rocksdb", records, reps, gid)
            atomic_json(path / "statistics.json", stats)
            VectorStore.build(path / "faiss", reps, matrix, model="qwen3-embedding-4b", source_generation=gid)
            np.save(path / "compatibility-anchor.npy", anchor, allow_pickle=False)
            atomic_json(path / "embedding-provenance.json", provenance)
            with EvidenceStore(path / "rocksdb", generation_id=gid) as store:
                verification = store.verify(records, reps)
            vectors = VectorStore(path / "faiss")
            try:
                verify_vectors(vectors, records, reps, gid)
            finally:
                vectors.close()
            files = {str(p.relative_to(path)): sha(p) for p in path.rglob("*") if p.is_file() and "rocksdb" not in p.parts and "metadata.rocks" not in p.parts}
            manifest = {**old_manifest, "generation_id": gid, "bindings": bindings, "files": files,
                        "canonical_sha256": digest(records), "search_sha256": digest(reps), "counts": stats,
                        "vector_count": len(reps), "verification": verification,
                        "unit_normalization": staged["counts"] | {"protocol": PROTOCOL, "raw_values_unchanged": True}}
            atomic_json(path / "manifest.json", manifest)
            atomic_json(path / "ready.json", {"generation_id": gid, "manifest_sha256": sha(path / "manifest.json")})
            path.rename(target)
    descriptor = {"protocol": base["protocol"], "status": "source_units_published", "generation_id": gid,
                  "path": str(target), "manifest_sha256": sha(target / "manifest.json"), "ready_sha256": sha(target / "ready.json")}
    verify_generation(descriptor)
    descriptor_path = str(BASE / "searchable.json")
    atomic_json(descriptor_path, descriptor)
    if activate:
        atomic_json("artifacts/revamp/active.json", {"runtime": "grounded_relational_v2", "descriptor": descriptor_path,
                    "generation_id": gid, "manifest_sha256": descriptor["manifest_sha256"],
                    "coverage": "15 real papers; source-defined units; qualitative native bars; unresolved regions remain explicit"})
    return descriptor
