"""Build protocol-bound nested indexes and freeze requests before cost fitting."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

from evidence_planner.dataset_audit import nested_controlled_subset
from evidence_planner.datasets import load_dataset, save_dataset, synthetic
from evidence_planner.evaluation import compile_workload
from evidence_planner.hybrid import PredicateTable
from evidence_planner.storage import Store, dumps
from evidence_planner.text_indexing import atomic_json


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if dumps(json.loads(path.read_text())) != dumps(value):
            raise ValueError(f"Frozen content differs at {path}; create a new protocol version")
        return
    atomic_json(path, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["controlled", "source_shaped"], action="append")
    args = parser.parse_args()
    protocol_path = Path("docs/evaluation/planner-protocol-v1.json")
    protocol = json.loads(protocol_path.read_text())
    for file, digest in protocol["implementation_sha256"].items():
        if hashlib.sha256(Path(file).read_bytes()).hexdigest() != digest:
            raise ValueError("Frozen generator changed")
    root = Path("artifacts/evaluation/v1")
    root.mkdir(parents=True, exist_ok=True)
    for role in ["calibration", "evaluation"]:
        seed = protocol[f"{role}_seed"]
        for track in args.track or protocol["data_tracks"]:
            if track == "controlled":
                base, entities = synthetic(seed)
                base_path = Path(f"data/generated/evaluation-controlled-{seed}.json")
                if not base_path.exists():
                    save_dataset(base_path, base, entities)
            else:
                report = json.loads(Path(f"artifacts/realistic-mock-{seed}.json").read_text())
                base_path = Path(report["dataset"])
                base, entities = load_dataset(base_path)
            for size in protocol["observation_counts"]:
                if track == "controlled":
                    rows, related = nested_controlled_subset(base, entities, size)
                    dataset = (
                        base_path
                        if size == len(base)
                        else Path(f"data/generated/evaluation-controlled-{seed}-{size}.json")
                    )
                    if not dataset.exists():
                        save_dataset(dataset, rows, related)
                else:
                    scale = next(s for s in report["scales"] if s["size"] == size)
                    dataset = Path(scale["path"])
                    rows, related = load_dataset(dataset)
                target = Path(f"data/indexes/evaluation-v1-{track}-{seed}-{size}-groupstats-v1")
                started = perf_counter()
                built_now = not target.exists()
                if built_now:
                    with tempfile.TemporaryDirectory(prefix="evaluation-private-", dir=target.parent) as tmp:
                        private = Path(tmp) / "index"
                        Store.build(private, rows, related)
                        with Store(private) as store:
                            PredicateTable.build(
                                store,
                                private / "predicates.json",
                                predicate_id="hierarchical",
                                generation=f"{role}-{track}-{size}",
                                decisions={
                                    c["id"]: (
                                        "unknown"
                                        if c["semantic_truth"]["hierarchical"] is None
                                        else "true"
                                        if c["semantic_truth"]["hierarchical"]
                                        else "false"
                                    )
                                    for c in related["method_configuration"]
                                },
                                provenance="frozen_fictional_generator_truth; local policy replay excludes live inference",
                            )
                        atomic_json(
                            private / "build.json",
                            {
                                "build_and_policy_ms": (perf_counter() - started) * 1000,
                                "qualification": "Fresh local RocksDB build and predicate publication; excludes source generation and embedding.",
                            },
                        )
                        private.rename(target)
                requests = compile_workload(rows, track=track, role=role, protocol=protocol)
                with Store(target) as store:
                    manifest = json.loads(store.db[b"meta/manifest"])
                value = {
                    "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                    "role": role,
                    "track": track,
                    "seed": seed,
                    "size": size,
                    "dataset": str(dataset),
                    "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                    "index": str(target),
                    "manifest": manifest,
                    "requests": requests,
                }
                immutable_json(root / f"workload-{role}-{track}-{size}.json", value)
                print(
                    json.dumps(
                        {
                            "role": role,
                            "track": track,
                            "size": size,
                            "requests": len(requests),
                            "built_now": built_now,
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
