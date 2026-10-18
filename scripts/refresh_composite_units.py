"""Stage all-table population/unit disambiguation, optionally publish and activate."""

import argparse
import json
from collections import Counter
from pathlib import Path

from evidence_planner.revamp.composite_units import normalize
from evidence_planner.revamp.publication import verify_generation
from evidence_planner.revamp.source_adapter import read, sha
from evidence_planner.revamp.table_refresh import publish
from evidence_planner.revamp.unit_publication import raw_values, validate_proofs
from evidence_planner.text_indexing import atomic_json


def stage():
    base_path = "data/revamp/attributes-v1/searchable.json"
    descriptor = read(base_path)
    verify_generation(descriptor)
    sources = read("data/revamp/full-pilot-v5/manifest.json")
    packs = {}
    for entry in sources["packs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Pinned pack changed")
        packs[entry["paper_id"]] = read(entry["path"])
    root = Path("data/revamp/composite-units-v2")
    (root / "tables").mkdir(parents=True, exist_ok=True)
    outputs = []
    counts = Counter()
    for line in (Path(descriptor["path"]) / "canonical.jsonl").open():
        record = json.loads(line)
        if record["kind"] != "table_extraction":
            continue
        counts["tables_examined"] += 1
        table, changes = normalize(packs[record["paper_id"]], record["data"])
        if raw_values(table) != raw_values(record["data"]):
            raise ValueError("Original value changed")
        validate_proofs(packs[record["paper_id"]], table)
        if changes:
            path = root / "tables" / (table["region_id"] + ".json")
            atomic_json(path, table)
            outputs.append({"path": str(path), "sha256": sha(path), "region_id": table["region_id"]})
            counts["cells_changed"] += len(changes)
            counts["tables_changed"] += 1
    code = [
        "src/evidence_planner/revamp/composite_units.py",
        "src/evidence_planner/revamp/table_refresh.py",
        __file__.split("Group Project/")[-1],
    ]
    result = {
        "protocol": "composite-header-units-v2",
        "base_descriptor": base_path,
        "base_generation": descriptor["generation_id"],
        "bindings": {p: sha(p) for p in [base_path, "data/revamp/full-pilot-v5/manifest.json", *code]},
        "packs": sources["packs"],
        "outputs": outputs,
        "counts": dict(counts),
    }
    path = root / "stage.json"
    atomic_json(path, result)
    return path, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish", action="store_true")
    p.add_argument("--embed", action="store_true")
    p.add_argument("--activate", action="store_true")
    args = p.parse_args()
    path, result = stage()
    print(json.dumps(result["counts"]), flush=True)
    if args.publish:
        print(json.dumps(publish(path, embed=args.embed, activate=args.activate)), flush=True)
