"""Add source-backed categorical memberships to existing mock scales without new embeddings."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evidence_planner.revamp.mock_attributes import build
from evidence_planner.revamp.overlay_publication import publish
from evidence_planner.revamp.publication import verify_generation
from evidence_planner.revamp.source_adapter import read, sha
from evidence_planner.text_indexing import atomic_json


def run(seed, size):
    base_path = f"data/revamp/mock-aligned-{seed}/{size}.json"
    base = read(base_path)
    verify_generation(base)
    records = [json.loads(line) for line in (Path(base["path"]) / "canonical.jsonl").open()]
    additions = build(records)
    path = Path(f"artifacts/revamp/mock-attributes-{seed}/{size}/records.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, additions)
    root = Path(f"data/revamp/mock-attributes-{seed}/{size}")
    root.mkdir(parents=True, exist_ok=True)
    code = ["src/evidence_planner/revamp/mock_attributes.py", __file__.split("Group Project/")[-1]]
    staged = {
        "protocol": "generated-field-attributes-v1",
        "base_descriptor": base_path,
        "base_generation": base["generation_id"],
        "bindings": {p: sha(p) for p in [base_path, *code]},
        "outputs": [{"path": str(path), "sha256": sha(path), "paper_id": "synthetic_multiple"}],
        "seed": seed,
        "measurements": size,
        "counts": dict(Counter(r["kind"] for r in additions)),
        "scoring_truth_path": str(Path(base["path"]) / "evaluation-truth.json"),
    }
    stage_path = root / "stage.json"
    atomic_json(stage_path, staged)
    descriptor = publish(stage_path, additions, code_paths=code, activate=False)
    print(
        json.dumps(
            {
                "seed": seed,
                "measurements": size,
                "new_records": len(additions),
                "descriptor": str(root / "searchable.json"),
                "generation_id": descriptor["generation_id"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=5101)
    p.add_argument("--scales", nargs="+", type=int, default=[1000])
    args = p.parse_args()
    for size in args.scales:
        run(args.seed, size)
