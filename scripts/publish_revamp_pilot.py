"""M6: publish/check a fresh three-paper RocksDB/FAISS generation; leave the app unchanged."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evidence_planner.revamp.embeddings import embed_query
from evidence_planner.revamp.publication import BASE, prepare, publish, verify_generation
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.revamp.store import EvidenceStore
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vectors import VectorStore

# Source-region retrieval probes, frozen before embedding/query outputs. Not pilot QA gold.
PROBES = [
    {"query": "How does WebVoyager mark interactive webpage elements in screenshots?",
     "paper": "2401.13919v4", "region": "2401.13919v4-picture-2"},
    {"query": "How do thought, action and observation connect in WebVoyager's workflow?",
     "paper": "2401.13919v4", "region": "2401.13919v4-picture-1"},
    {"query": "What are the four stages of AutoWebWorld's environment and trajectory generation pipeline?",
     "paper": "2602.14296v1", "region": "2602.14296v1-picture-2"},
    {"query": "How does WALT discover reusable tools through strategic exploration and construction?",
     "paper": "2510.01524v1", "region": "2510.01524v1-picture-1"},
    {"query": "What success rates does WebVoyager report for GAIA Level 1 and Level 2?",
     "paper": "2401.13919v4", "region": "2401.13919v4-picture-5"},
    {"query": "What does AutoWebWorld report about the cost of FSM generation, website generation and task generation?",
     "paper": "2602.14296v1", "region": "2602.14296v1-table-1"},
]


def probes(descriptor, *, allow_requests=False):
    root = Path(descriptor["path"])
    manifest = read(root / "manifest.json")
    anchor = np.load(root / "compatibility-anchor.npy", allow_pickle=False)
    directory = Path("artifacts/revamp-pilot-queries") / descriptor["generation_id"][:24]
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    vectors = VectorStore(root / "faiss")
    try:
        with EvidenceStore(root / "rocksdb", generation_id=descriptor["generation_id"]) as store:
            for probe in PROBES:
                key = digest([probe["query"], manifest["embedding_contract"], descriptor["generation_id"]])
                path, meta = directory / (key+".npy"), directory / (key+".json")
                if not path.exists() or not meta.exists():
                    if not allow_requests:
                        raise FileNotFoundError("Query embedding missing; --probe permits bounded query requests")
                    query, info = embed_query(probe["query"], manifest["embedding_contract"], anchor)
                    np.save(path, query, allow_pickle=False)
                    atomic_json(meta, {"key": key, "vector_sha256": sha(path), "request_info": info})
                saved = read(meta)
                if saved["key"] != key or saved["vector_sha256"] != sha(path):
                    raise ValueError("Query embedding identity changed")
                query = np.load(path, allow_pickle=False)
                hits = vectors.search(query, k=20, plan="P06")["hits"]
                candidates, seen = [], set()
                for h in hits:
                    rep = vectors.record(h["id"])
                    if rep["parent_id"] in seen:
                        continue
                    seen.add(rep["parent_id"])
                    record = store.get(rep["parent_id"])
                    regions = set(rep["record_refs"])
                    if record["kind"] == "passage":
                        regions.update("region:"+x["region_id"] for x in record["data"]["region_links"])
                    candidates.append({"id": h["id"], "parent_id": rep["parent_id"], "paper_id": rep["paper_id"],
                                       "kind": rep["label"], "score": h["score"], "region_ids": sorted(r for r in regions if r.startswith("region:"))})
                top = candidates[:5]
                matched = [i+1 for i, h in enumerate(candidates) if h["paper_id"] == probe["paper"] and
                           "region:"+probe["region"] in h["region_ids"]]
                results.append(probe | {"expected_region_top5": bool(matched and matched[0] <= 5),
                    "first_expected_region_rank_within_20_candidates": matched[0] if matched else None,
                    "top5_distinct_parents": top, "query_vector_path": str(path), "query_vector_sha256": sha(path),
                    "query_metadata_path": str(meta), "query_metadata_sha256": sha(meta)})
            # A real RocksDB posting lookup followed by indexed extrema, without scanning all measurements.
            numeric = []
            for gid, stats in sorted(store.stats["numeric_groups"].items())[:3]:
                high = store.ordered(gid, direction="higher", limit=1)[0]
                fact = store.get(high["id"])
                if fact["id"] not in store.posting("region_id", stats["region_id"]):
                    raise ValueError("Numerical record missing from source-region posting")
                numeric.append({"group_id": gid, "maximum": high, "source_word_ids": fact["data"]["source"]["word_ids"]})
    finally:
        vectors.close()
    report = {"generation_id": descriptor["generation_id"], "query_contract": manifest["embedding_contract"],
        "qualification": "Six development source-region retrieval probes plus source-local index lookups; not end-to-end answering or the 26-question QA run. No tuning/removal based on outcomes.",
        "query_probe_definition_sha256": digest(PROBES), "passed_top5": sum(r["expected_region_top5"] for r in results),
        "total": len(results), "probes": results, "numeric_lookups": numeric}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Build/validate canonical inputs in memory; no embeddings or DB publication")
    parser.add_argument("--embed", action="store_true", help="Allow bounded document embedding calls and publish")
    parser.add_argument("--probe", action="store_true", help="Allow six query embedding calls; retrieval runs over the published stores")
    parser.add_argument("--check", action="store_true", help="Verify saved stores and replay saved probes without network")
    args = parser.parse_args()
    if args.prepare:
        records, reps, _ = prepare()
        print(json.dumps({"entities": len(records), "kinds": dict(Counter(r["kind"] for r in records)),
                          "vectors": len(reps), "representations": dict(Counter(r["label"] for r in reps))}, indent=2))
        return
    if args.check:
        descriptor = read(BASE / "manifest.json")
        report = verify_generation(descriptor)
        if (BASE / "retrieval-checks.json").exists():
            if probes(descriptor) != read(BASE / "retrieval-checks.json"):
                raise ValueError("Saved retrieval probes differ")
        print(json.dumps(report, indent=2))
        return
    descriptor = read(BASE / "manifest.json") if args.probe and not args.embed else publish(allow_embeddings=args.embed)
    if args.probe:
        report = probes(descriptor, allow_requests=True)
        atomic_json(BASE / "retrieval-checks.json", report)
        print(json.dumps({"retrieval_top5": [report["passed_top5"], report["total"]]}, indent=2))
    print(json.dumps(descriptor, indent=2))


if __name__ == "__main__":
    main()
