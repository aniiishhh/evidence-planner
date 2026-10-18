"""One offline physical rebuild of the active revamp from saved canonical inputs."""

import argparse
import json
import tempfile
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import numpy as np

from evidence_planner.revamp.native_catalog import NativeCatalog
from evidence_planner.revamp.native_index import NativeIndex
from evidence_planner.revamp.ordered_store import EvidenceStore
from evidence_planner.revamp.publication import verify_generation, verify_vectors
from evidence_planner.revamp.source_adapter import digest, sha
from evidence_planner.vectors import VectorStore


def run(descriptor, output):
    if output.exists():
        raise FileExistsError("Saved verification exists; read it or explicitly choose a fresh output path")
    started = perf_counter()
    d = json.loads(descriptor.read_text())
    source = Path(d["path"])
    verify_generation(d)
    records = [json.loads(line) for line in (source / "canonical.jsonl").read_text().splitlines()]
    reps = json.loads((source / "search-records.json").read_text())
    matrix = np.load(source / "faiss/vectors.npy", allow_pickle=False)
    original = VectorStore(source / "faiss")
    report = {
        "generation_id": d["generation_id"], "descriptor_sha256": sha(descriptor),
        "script_sha256": sha(__file__), "canonical_sha256": digest(records),
        "representations_sha256": digest(reps),
        "qualification": "Fresh RocksDB/FAISS/native-index rebuild from saved canonical records and genuine embeddings. No inference, downloads or PDF extraction. Does not establish source or answer accuracy.",
    }
    try:
        with tempfile.TemporaryDirectory(prefix="revamp-rebuild-") as temporary:
            stage = Path(temporary)
            # This is the current publication builder, including order-preserving
            # tie keys; the historical builder is intentionally retained separately.
            EvidenceStore.build(stage / "rocksdb", records, reps, d["generation_id"])
            VectorStore.build(stage / "faiss", reps, matrix, model=original.manifest["model"],
                              source_generation=d["generation_id"])
            with EvidenceStore(stage / "rocksdb", generation_id=d["generation_id"]) as store:
                report["store_verification"] = store.verify(records, reps)
                papers = {r["paper_id"]: {k: r["data"][k] for k in ["short_name", "title", "abstract_url"]}
                          for r in records if r["kind"] == "paper"}
                catalog = NativeCatalog(store, papers)
                index = NativeIndex(stage, catalog, d["generation_id"])
                try:
                    for gid, group in catalog.columns.items():
                        if index.posting(gid) != sorted(group["record_ids"]):
                            raise ValueError("Native posting differs from canonical source IDs")
                        facts = [catalog.facts[oid] for oid in group["record_ids"]
                                 if oid in catalog.facts and catalog.facts[oid]["data"]["value"]["kind"] == "printed"]
                        for direction in ["lower", "higher"]:
                            expected = sorted(facts, key=lambda r: (
                                Decimal(r["data"]["value"]["raw_decimal"]).copy_negate()
                                if direction == "higher" else Decimal(r["data"]["value"]["raw_decimal"]), r["id"]))
                            got = index.ordered(gid, direction=direction) if facts else []
                            if [v["id"] for v in got] != [r["id"] for r in expected]:
                                raise ValueError("Native covering order differs from Decimal reference")
                    report["native_columns_checked"] = len(catalog.columns)
                finally:
                    index.close()
            rebuilt = VectorStore(stage / "faiss")
            try:
                verify_vectors(rebuilt, records, reps, d["generation_id"])
                probes = []
                for pos in [0, len(reps) // 2, len(reps) - 1]:
                    before = original.search(matrix[pos], k=5, plan="P06")["hits"]
                    after = rebuilt.search(matrix[pos], k=5, plan="P06")["hits"]
                    if [h["id"] for h in before] != [h["id"] for h in after]:
                        raise ValueError("Rebuilt exact vector neighbors differ")
                    probes.append({"position": pos, "neighbor_ids": [h["id"] for h in after]})
                report.update(vector_count=len(reps), neighbor_probes=probes)
            finally:
                rebuilt.close()
    finally:
        original.close()
    report.update(status="passed", elapsed_seconds=perf_counter() - started)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptor", type=Path, default=Path("data/revamp/composite-units-v2/searchable.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/results/revamp-rebuild-v1.json"))
    args = parser.parse_args()
    run(args.descriptor, args.output)
