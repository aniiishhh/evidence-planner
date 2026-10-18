"""Immutable overlay of source-native chart relationships on an existing generation."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from evidence_planner.revamp.bar_relations import color_distance, prepare
from evidence_planner.revamp.embeddings import compatible_anchor, embed_texts
from evidence_planner.revamp.expansion import atomic_json
from evidence_planner.revamp.ordered_store import EvidenceStore
from evidence_planner.revamp.publication import verify_generation, verify_vectors
from evidence_planner.revamp.representations import REPRESENTATION, validate_records
from evidence_planner.revamp.source_adapter import digest, read, sha, split_paragraph
from evidence_planner.vectors import VectorStore


def relation_text(relation):
    left, right = relation["left_series"]["text"], relation["right_series"]["text"]
    comparison = (f"{left} has a {relation['relation']} displayed bar than {right}"
                  if relation["relation"] != "indistinguishable" else f"{left} and {right} have indistinguishable displayed bar heights within the extraction margin")
    return (f"Panel: {relation['panel']['text']}. Category: {relation['category']['text']}. {comparison}. "
            + ("This category is a printed summary. " if relation["is_summary"] else "")
            + "Qualitative source-geometry comparison on one shared axis; exact numerical chart values are not extracted.")


def overlay(records, outputs):
    registry = {r["id"]: r for r in records}
    words = {}
    for r in records:
        if r["kind"] == "source_page":
            words.setdefault(r["paper_id"], set()).update(w["id"] for w in r["data"]["words"])
    added, reps = [], []
    for result in outputs:
        region_id = "region:" + result["region_id"]
        parent = "figure:" + result["region_id"]
        region = registry[region_id]
        title = registry["paper:" + result["paper_id"]]["data"]["title"]
        if parent not in registry or region["paper_id"] != result["paper_id"]:
            raise ValueError("Bar relationships do not belong to this published source")

        def put(kind, key, data, text):
            oid = kind + ":" + result["region_id"] + ":" + key
            added.append({"id": oid, "kind": kind, "paper_id": result["paper_id"],
                          "parent_ids": [parent, region_id], "anchor_ids": region["anchor_ids"],
                          "data": {**data, "text": text, "region_id": region_id,
                                   "source_protocol": result["protocol"], "source_sha256": result["source_sha256"]}})
            content = title + "\n" + text
            for i, (start, end, _) in enumerate(split_paragraph(content, 512, 32)):
                piece = content[start:end]
                reps.append({"id": f"search:{oid}:{i}", "parent_id": oid, "paper_id": result["paper_id"],
                             "label": "figure", "content": piece, "char_span": [start, end],
                             "representation": REPRESENTATION, "record_refs": [oid, parent, region_id],
                             "content_sha256": digest(piece)})

        for relation in result["relations"]:
            sources = [relation[k] for k in ["panel", "category", "left_series", "right_series"]] + relation["source_ticks"]
            ids = {wid for source in sources for wid in source["word_ids"]}
            if ids - words[result["paper_id"]]:
                raise ValueError("Chart label source words do not belong to this paper")
            put("chart_relation", digest(relation)[:20], {"relation": relation, "source_word_ids": sorted(ids)}, relation_text(relation))
        details = []
        for item in result["coverage"]:
            status = "missing native bars for " + ", ".join(item["missing_series"]) if item["missing_series"] else "all legend-series bars mapped"
            details.append(f"{item['panel']['text']} / {item['category']['text']}: {status}")
        # Account for colored native rectangles beyond the model's listed categories.
        # An omitted label must not silently create a complete-looking population.
        anchor_data = [registry[aid]["data"] for aid in region["anchor_ids"]]
        pack = {"paper": registry["paper:" + result["paper_id"]]["data"], "anchors": anchor_data,
                "words_by_page": {str(a["page"]): registry[f"source_page:{result['paper_id']}:{a['page']}"]["data"]["words"] for a in anchor_data}}
        geometry = prepare(pack, region["data"])
        legends = {s["legend_id"] for s in result["legend"]}
        colored = {r["id"] for r in geometry["rectangles"].values() if r["id"] not in legends
                   and any(color_distance(r["fill"], s["color"]) < 0.02 for s in result["legend"])}
        paired = {r["id"] for relation in result["relations"] for r in relation["source_rectangles"]}
        unpaired = sorted(colored - paired)
        text = ("Bar-relationship coverage. " + "; ".join(details)
                + f". Native colored rectangles without a validated pair: {len(unpaired)}. "
                + "Missing/unpaired bars never establish zero or an exhaustive negative finding. Source label attribution is automatically checked, not independently human-verified.")
        put("chart_relation_coverage", "coverage", {"coverage": result["coverage"],
            "unpaired_native_rectangles": unpaired, "qualification": result["qualification"]}, text)
    return added, reps


def publish(*, embed=False, activate=False):
    stage_path = "data/revamp/bar-relations-v1/stage.json"
    stage = read(stage_path)
    if stage["status"] != "staged":
        raise ValueError("Bar ingestion has not completed")
    for path, expected in stage["bindings"].items():
        if sha(path) != expected:
            raise ValueError("Bar extraction code or source changed")
    base = read(stage["base_descriptor"])
    verify_generation(base)
    old_path = Path(base["path"])
    old_manifest = read(old_path / "manifest.json")
    records = [json.loads(line) for line in (old_path / "canonical.jsonl").open()]
    reps = read(old_path / "search-records.json")
    outputs = []
    for entry in stage["outputs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Staged bar result changed")
        if entry["status"] == "source_geometry_checked":
            outputs.append(read(entry["path"]))
    if not outputs:
        raise ValueError("No validated bar relationships to publish")
    added, extra_reps = overlay(records, outputs)
    records = sorted([*records, *added], key=lambda r: r["id"])
    reps = sorted([*reps, *extra_reps], key=lambda r: r["id"])
    validate_records(records, reps)
    old_vectors = VectorStore(old_path / "faiss")
    try:
        mapping = {r["content"]: np.array(old_vectors.vectors[i]) for i, r in enumerate(old_vectors.records)}
    finally:
        old_vectors.close()
    old_embedding = read(old_path / "embedding-provenance.json")
    anchor = np.load(old_path / "compatibility-anchor.npy", allow_pickle=False)
    missing = sorted({r["content"] for r in reps} - mapping.keys())
    fresh, new_anchor, provenance = embed_texts(missing, cache_root="data/cache/revamp-bar-embeddings-v1", allow_requests=embed)
    compatible_anchor(anchor, new_anchor)
    if provenance["contract"] != old_embedding["contract"]:
        raise ValueError("Chart and existing document embeddings differ")
    mapping.update(zip(missing, fresh, strict=True))
    matrix = np.asarray([mapping[r["content"]] for r in reps], dtype="float32")
    bindings = {**old_manifest["bindings"], **stage["bindings"],
                **{p: sha(p) for p in [stage_path, "src/evidence_planner/revamp/bar_publication.py", "scripts/publish_bar_relations.py"]},
                **{e["path"]: e["sha256"] for e in stage["outputs"]}}
    gid = digest({"bindings": bindings, "canonical": digest(records), "search": digest(reps),
                  "matrix": hashlib.sha256(matrix.tobytes()).hexdigest(), "contract": provenance["contract"]})
    root = Path("data/revamp/generations/pilot-expanded")
    target = root / gid[:24]
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix="chart-building-", dir=root) as temp:
            path = Path(temp) / "generation"
            path.mkdir()
            (path / "canonical.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            atomic_json(path / "search-records.json", reps)
            stats = EvidenceStore.build(path / "rocksdb", records, reps, gid)
            atomic_json(path / "statistics.json", stats)
            VectorStore.build(path / "faiss", reps, matrix, model="qwen3-embedding-4b", source_generation=gid)
            np.save(path / "compatibility-anchor.npy", anchor, allow_pickle=False)
            atomic_json(path / "embedding-provenance.json", provenance | {"reused_representation_count": len(reps) - len(extra_reps)})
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
                        "bar_relations": {"candidate_figures": len(stage["outputs"]), "supported_figures": len(outputs),
                                          "relations": sum(len(r["relations"]) for r in outputs), "scalars_extracted": False}}
            atomic_json(path / "manifest.json", manifest)
            atomic_json(path / "ready.json", {"generation_id": gid, "manifest_sha256": sha(path / "manifest.json")})
            path.rename(target)
    descriptor = {"protocol": base["protocol"], "status": "bar_relations_published", "generation_id": gid,
                  "path": str(target), "manifest_sha256": sha(target / "manifest.json"), "ready_sha256": sha(target / "ready.json")}
    verify_generation(descriptor)
    descriptor_path = "data/revamp/bar-relations-v1/searchable.json"
    atomic_json(descriptor_path, descriptor)
    if activate:
        atomic_json("artifacts/revamp/active.json", {"runtime": "grounded_relational_v2", "descriptor": descriptor_path,
                    "generation_id": gid, "manifest_sha256": descriptor["manifest_sha256"],
                    "coverage": "15 real papers; native bar relationships are qualitative; unresolved source regions remain explicit"})
    return descriptor
