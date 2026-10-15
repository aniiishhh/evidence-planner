"""Audit current controlled datasets and derive genuinely nested scale views."""

import argparse
import hashlib
import json
from pathlib import Path

from evidence_planner.dataset_audit import audit, nested_controlled_subset
from evidence_planner.datasets import load_dataset, save_dataset
from evidence_planner.storage import dumps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--write-subsets", action="store_true")
    args = parser.parse_args()
    reports = []
    for seed in args.seed or [510, 911]:
        source = Path(f"data/generated/mock-v2-{seed}.json")
        rows, entities = load_dataset(source)
        base_ids = {r.id: r.model_dump() for r in rows}
        scales = []
        previous = set()
        for n in (1000, 10000, 25000, 50000):
            subset, related = nested_controlled_subset(rows, entities, n)
            current = {r.id for r in subset}
            if not previous <= current:
                raise RuntimeError("Scale datasets are not nested")
            if any(base_ids[r.id] != r.model_dump() for r in subset):
                raise RuntimeError("Retained source values changed during scaling")
            previous = current
            path = source if n == len(rows) else Path(f"data/generated/controlled-nested-v2-{seed}-{n}.json")
            if args.write_subsets and n != len(rows):
                save_dataset(path, subset, related)
            scales.append(
                {
                    "size": n,
                    "path": str(path),
                    "observations_sha256": hashlib.sha256(
                        dumps([r.model_dump() for r in subset])
                    ).hexdigest(),
                    "audit": audit(subset, related),
                }
            )
        reports.append(
            {
                "seed": seed,
                "source": str(source),
                "base_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "selection": "round-robin over five scopes; fixed shuffled configuration IDs; complete 20-claim blocks; values not inspected for selection",
                "scales": scales,
            }
        )
        print(
            json.dumps({"seed": seed, "base_rows": len(rows), "nested_sizes": [s["size"] for s in scales]}),
            flush=True,
        )
    output = Path("artifacts/dataset-audit.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "datasets": reports,
                "qualification": "Controlled synthetic distributions. A separate source-informed realistic workload is still required; do not rename this stress generator as a real-population model.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
