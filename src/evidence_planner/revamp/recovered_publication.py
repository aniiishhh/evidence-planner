"""Publish expanded evidence without overwriting the historical three-paper generation."""

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from evidence_planner.revamp.embeddings import compatible_anchor, embed_texts
from evidence_planner.revamp.expansion import BASE, CODE, atomic_json
from evidence_planner.revamp.ordered_store import EvidenceStore
from evidence_planner.revamp.publication import verify_generation, verify_vectors
from evidence_planner.revamp.representations import PROTOCOL, build_records
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.vectors import VectorStore


def coverage_rank(result):
    """Same source-only criterion for every table; never use question/answer outcomes."""
    count = len(result.get("accepted", []))
    return (bool(count), not bool(result.get("quality", {}).get("errors", [])), count)


def publish(*, allow_embeddings=False, activate=False, source_base=BASE, reuse_descriptor):
    source_base = Path(source_base)
    source = read(source_base / "manifest.json")
    if source["status"] != "staged":
        raise ValueError("All pilot regions must finish staging before publication")
    for p, expected in source["bindings"].items():
        if sha(p) != expected:
            raise ValueError("Ingestion implementation changed")
    packs = []
    for e in source["packs"]:
        if sha(e["path"]) != e["sha256"]:
            raise ValueError("Source pack changed")
        packs.append(read(e["path"]))
    by_paper = {p["paper"]["paper_id"]: p for p in packs}
    historical_manifest = "data/revamp/full-pilot-v1/manifest.json"
    same_historical_packs = source["packs"] == read(historical_manifest)["packs"]
    tables, figures, rejected, selections, extra_bindings = [], [], [], [], {}
    for e in source["outputs"]:
        if sha(e["path"]) != e["sha256"]:
            raise ValueError("Extraction output changed")
        r = read(e["path"])["result"]
        table = "-table-" in e["region_id"]
        previous = Path("artifacts/revamp/full-pilot-v1/results") / (e["region_id"] + ".json")
        if table and source.get("transport") and same_historical_packs and previous.exists():
            old = read(previous)["result"]
            if (
                (
                    not r.get("source_input_sha256")
                    or old.get("source_input_sha256") == r.get("source_input_sha256")
                )
                and old.get("paper_id") == r.get("paper_id")
                and bool(old.get("accepted"))
                and coverage_rank(old) > coverage_rank(r)
            ):
                selections.append(
                    {
                        "region_id": e["region_id"],
                        "selected": str(previous),
                        "new_attempt": e["path"],
                        "reason": "retain_better_source_checked_coverage",
                        "selected_accepted": len(old.get("accepted", [])),
                        "new_accepted": len(r.get("accepted", [])),
                    }
                )
                extra_bindings[str(previous)] = sha(previous)
                extra_bindings[historical_manifest] = sha(historical_manifest)
                r = old
        if "context_bundle" not in r:
            rejected.append({"region_id": e["region_id"], "reason": "quarantined_without_context"})
            continue
        try:
            # Per-region foreign-key validation isolates unsupported output without changing its values.
            build_records([by_paper[r["paper_id"]]], [r] if table else [], [] if table else [r])
        except (ValueError, KeyError) as error:
            rejected.append(
                {
                    "region_id": e["region_id"],
                    "reason": "invalid_record_graph",
                    "error_type": type(error).__name__,
                }
            )
            continue
        (tables if table else figures).append(r)
    records, reps = build_records(packs, tables, figures)
    previous = read(reuse_descriptor)
    verify_generation(previous)
    previous_path = Path(previous["path"])
    old = VectorStore(previous_path / "faiss")
    try:
        old_map = {r["content"]: np.array(old.vectors[i]) for i, r in enumerate(old.records)}
    finally:
        old.close()
    missing = sorted({r["content"] for r in reps} - old_map.keys())
    old_provenance = read(previous_path / "embedding-provenance.json")
    old_anchor = np.load(previous_path / "compatibility-anchor.npy", allow_pickle=False)
    if missing:
        fresh, anchor, embedding = embed_texts(
            missing, cache_root="data/cache/revamp-expanded-embeddings-v1", allow_requests=allow_embeddings
        )
        if embedding["contract"] != old_provenance["contract"]:
            raise ValueError("New document embedding service differs from the existing generation")
        compatible_anchor(old_anchor, anchor)
        old_map.update(zip(missing, fresh, strict=True))
    else:
        anchor, embedding = old_anchor, {"contract": old_provenance["contract"], "fresh_requests": 0}
    matrix = np.asarray([old_map[r["content"]] for r in reps], dtype="float32")
    binding_paths = [
        *CODE,
        *source["bindings"],
        __file__.split("Group Project/")[-1],
        "scripts/publish_recovered_pilot.py",
        str(source_base / "manifest.json"),
        "src/evidence_planner/revamp/representations.py",
        "src/evidence_planner/revamp/store.py",
        "src/evidence_planner/revamp/ordered_store.py",
        "src/evidence_planner/revamp/embeddings.py",
        "src/evidence_planner/vectors.py",
        "src/evidence_planner/vector_metadata.py",
        "src/evidence_planner/provider.py",
    ]
    binding_paths.extend([str(reuse_descriptor), str(previous_path / "embedding-provenance.json")])
    bindings = {p: sha(p) for p in binding_paths}
    bindings.update(extra_bindings)
    bindings.update({e["path"]: e["sha256"] for e in [*source["packs"], *source["outputs"]]})
    identity = digest(
        {
            "protocol": PROTOCOL,
            "bindings": bindings,
            "canonical": digest(records),
            "representations": digest(reps),
            "matrix": hashlib.sha256(matrix.tobytes()).hexdigest(),
            "contract": embedding["contract"],
        }
    )
    root = Path("data/revamp/generations/pilot-expanded")
    root.mkdir(parents=True, exist_ok=True)
    target = root / identity[:24]
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix="building-", dir=root) as directory:
            stage = Path(directory) / "generation"
            stage.mkdir()
            (stage / "canonical.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            atomic_json(stage / "search-records.json", reps)
            stats = EvidenceStore.build(stage / "rocksdb", records, reps, identity)
            atomic_json(stage / "statistics.json", stats)
            VectorStore.build(
                stage / "faiss", reps, matrix, model="qwen3-embedding-4b", source_generation=identity
            )
            np.save(stage / "compatibility-anchor.npy", anchor, allow_pickle=False)
            atomic_json(
                stage / "embedding-provenance.json",
                embedding
                | {"reused_representation_count": len(reps) - sum(r["content"] in missing for r in reps)},
            )
            with EvidenceStore(stage / "rocksdb", generation_id=identity) as store:
                verification = store.verify(records, reps)
            vectors = VectorStore(stage / "faiss")
            try:
                verify_vectors(vectors, records, reps, identity)
            finally:
                vectors.close()
            files = {
                str(p.relative_to(stage)): sha(p)
                for p in stage.rglob("*")
                if p.is_file() and "rocksdb" not in p.parts and "metadata.rocks" not in p.parts
            }
            manifest = {
                "protocol": PROTOCOL,
                "status": "ready",
                "generation_id": identity,
                "bindings": bindings,
                "files": files,
                "canonical_sha256": digest(records),
                "search_sha256": digest(reps),
                "embedding_contract": embedding["contract"],
                "counts": stats,
                "vector_count": len(reps),
                "verification": verification,
                "rejected_graphs": rejected,
                "source_only_selection": selections,
                "ingestion_transport": source.get("transport"),
                "coverage": {
                    "papers": len(packs),
                    "regions": len(source["outputs"]),
                    "table_extractions": len(tables),
                    "figure_extractions": len(figures),
                    "selected_status_counts": dict(
                        Counter(r.get("status", "reused_published_table") for r in [*tables, *figures])
                    ),
                    "warning": "Attempted detections and source-word checks are not an independently measured extraction accuracy rate.",
                },
            }
            atomic_json(stage / "manifest.json", manifest)
            atomic_json(
                stage / "ready.json",
                {"generation_id": identity, "manifest_sha256": sha(stage / "manifest.json")},
            )
            stage.rename(target)
    descriptor = {
        "protocol": PROTOCOL,
        "status": "expanded_pilot_published",
        "generation_id": identity,
        "path": str(target),
        "manifest_sha256": sha(target / "manifest.json"),
        "ready_sha256": sha(target / "ready.json"),
    }
    verify_generation(descriptor)
    descriptor_path = str(source_base / "searchable.json")
    atomic_json(descriptor_path, descriptor)
    if activate:
        atomic_json(
            "artifacts/revamp/active.json",
            {
                "runtime": "revamp_M7",
                "descriptor": descriptor_path,
                "generation_id": identity,
                "manifest_sha256": descriptor["manifest_sha256"],
                "coverage": "15-paper pilot; unresolved extractions remain explicit",
                "legacy": "evidence serve --legacy",
            },
        )
    return descriptor
