"""One bounded, question-independent pass over native grouped-bar candidates."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import pymupdf

from evidence_planner.revamp.bar_relations import extract, prepare
from evidence_planner.revamp.expansion import atomic_json
from evidence_planner.revamp.publication import verify_generation
from evidence_planner.revamp.source_adapter import read, sha


def run():
    descriptor_path = "data/revamp/full-pilot-v5/searchable.json"
    descriptor = read(descriptor_path)
    verify_generation(descriptor)
    stage = read("data/revamp/full-pilot-v5/manifest.json")
    packs = {e["paper_id"]: read(e["path"]) for e in stage["packs"]}
    records = [json.loads(line) for line in (Path(descriptor["path"]) / "canonical.jsonl").open()]
    out = Path("artifacts/revamp/native-bars-v1")
    bindings = {p: sha(p) for p in ["scripts/ingest_bar_relations.py",
                "src/evidence_planner/revamp/bar_relations.py", descriptor_path,
                "data/revamp/full-pilot-v5/manifest.json"]}
    candidates, excluded = [], []
    for record in records:
        if record["kind"] != "figure" or not any(p.get("chart_type") == "bar" for p in record["data"].get("panels", [])):
            continue
        pack = packs[record["paper_id"]]
        region = next(r for r in pack["regions"] if r["id"] == record["data"]["region_id"])
        try:
            prepare(pack, region)
            candidates.append((pack, region))
        except ValueError as error:
            excluded.append({"region_id": region["id"], "reason": str(error)})

    def process(pack, region):
        try:
            result = extract(pack, region, out)
            status = "source_geometry_checked"
        except (ValueError, KeyError, IndexError, RuntimeError, httpx.HTTPError) as error:
            result = {"region_id": region["id"], "paper_id": pack["paper"]["paper_id"],
                      "relations": [], "error": str(error)[:400]}
            status = "unsupported_or_unresolved"
        path = out / (region["id"] + ".json")
        atomic_json(path, result)
        entry = {"region_id": region["id"], "status": status, "path": str(path),
                 "sha256": sha(path), "relations": len(result["relations"])}
        print(json.dumps(entry), flush=True)
        return entry

    outputs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(process, p, r) for p, r in candidates]):
            outputs.append(future.result())
    if any(sha(p) != expected for p, expected in bindings.items()):
        raise RuntimeError("Ingestion source changed during the batch")
    atomic_json("data/revamp/bar-relations-v1/stage.json", {"status": "staged", "bindings": bindings,
        "base_descriptor": descriptor_path, "outputs": sorted(outputs, key=lambda e: e["region_id"]),
        "excluded": excluded, "pymupdf_version": pymupdf.VersionBind,
        "policy": "All native eligible bar figures; at most two metadata attempts; no QA references or answers used."})


if __name__ == "__main__":
    run()
