"""One bounded source-only recovery pass; keep prior outputs on unsupported layouts."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evidence_planner.revamp.expansion import atomic_json
from evidence_planner.revamp.expanded_publication import coverage_rank
from evidence_planner.revamp.grid_source import dense_grid, with_derived_words
from evidence_planner.revamp.grid_tables import extract
from evidence_planner.revamp.source_adapter import read, sha

BASE = Path("data/revamp/full-pilot-v5")
OUT = Path("artifacts/revamp/full-pilot-v5")


def run():
    previous_path = "data/revamp/full-pilot-v4/manifest.json"
    prior = read(previous_path)
    if prior["status"] != "staged":
        raise ValueError("Previous stage is incomplete")
    entries = {e["region_id"]: e for e in prior["outputs"]}
    paths = [
        *prior["bindings"],
        "scripts/recover_native_grids.py",
        "src/evidence_planner/revamp/grid_source.py",
        "src/evidence_planner/revamp/grid_tables.py",
        "src/evidence_planner/revamp/unit_semantics.py",
    ]
    bindings = {p: sha(p) for p in paths}
    if any(bindings[p] != expected for p, expected in prior["bindings"].items()):
        raise ValueError("Frozen prior-stage code changed")
    atomic_json(BASE / "manifest.json", {"status": "prepared", "bindings": bindings})

    def process(pack_entry):
        if sha(pack_entry["path"]) != pack_entry["sha256"]:
            raise ValueError("Source pack changed")
        pack = read(pack_entry["path"])
        anchors = {a["id"]: a for a in pack["anchors"]}
        regions = sorted(pack["regions"], key=lambda r: (
            anchors[r["anchor_ids"][0]]["page"],
            anchors[r["anchor_ids"][0]]["bbox_pdf_top_left"][1], r["id"],
        ))
        outputs, attempts, previous = [], [], None
        for region in regions:
            rid = region["id"]
            entry = entries[rid]
            if sha(entry["path"]) != entry["sha256"]:
                raise ValueError("Previous output changed")
            saved = read(entry["path"])
            original = saved["result"]
            attempt = None
            # Both topology and prior quality are source properties, not QA results.
            if "-table-" in rid and original.get("status") in {"partial", "quarantined"}:
                try:
                    dense_grid(pack, region)  # Reject unsupported shapes before any model call.
                    result, grid, headers, image = extract(pack, region, OUT / "headers", previous=previous)
                    previous = (grid, headers, image, rid)
                    attempt = {"region_id": rid, "status": result["status"],
                               "accepted": len(result["accepted"]), "previous_accepted": len(original.get("accepted", []))}
                    if coverage_rank(result) > coverage_rank(original):
                        derived = result["header_character_sources"]
                        pack = with_derived_words(pack, derived)
                        if result["native_grid"]["header_region"] != rid:
                            parent = result["native_grid"]["header_region"]
                            header_region = next(r for r in pack["regions"] if r["id"] == parent)
                            region = next(r for r in pack["regions"] if r["id"] == rid)
                            # Preserve the original caption; store the relationship separately.
                            region["continuation_of"] = parent
                            region["header_anchor_ids"] = header_region["anchor_ids"]
                            result["continuation_of"] = parent
                        saved = {"result": result, "previous": entry, "recovery": "native_dense_grid_v1"}
                        attempt["selected"] = True
                    else:
                        saved = {**saved, "native_grid_attempt": result}
                        attempt["selected"] = False
                except (ValueError, KeyError, IndexError, RuntimeError) as error:
                    attempt = {"region_id": rid, "status": "kept_previous", "reason": str(error)[:300]}
                    previous = None
                if attempt:
                    attempts.append(attempt)
                    print(json.dumps(attempt), flush=True)
            path = OUT / "results" / (rid + ".json")
            atomic_json(path, saved)
            outputs.append({"region_id": rid, "path": str(path), "sha256": sha(path),
                            "status": saved["result"]["status"],
                            "accepted": len(saved["result"].get("accepted", []))})
        path = OUT / "packs" / (pack["paper"]["paper_id"] + ".json")
        atomic_json(path, pack)
        return {"paper_id": pack_entry["paper_id"], "path": str(path), "sha256": sha(path)}, outputs, attempts

    packs, outputs, attempts = [], [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(process, p) for p in prior["packs"]]):
            pack, result, tries = future.result()
            packs.append(pack)
            outputs.extend(result)
            attempts.extend(tries)
    manifest = {**prior, "status": "staged", "bindings": bindings,
                "previous_stage": previous_path,
                "packs": sorted(packs, key=lambda p: p["paper_id"]),
                "outputs": sorted(outputs, key=lambda e: e["region_id"]),
                "recovery_policy": {"selection": "partial/quarantined dense native matrices",
                                    "header_attempts": 2, "qa_used": False,
                                    "unsupported": "retain_previous_without_retry"},
                "native_grid_attempts": attempts}
    atomic_json(BASE / "manifest.json", manifest)
    print(json.dumps({"done": len(outputs), "recovered": sum(a.get("selected", False) for a in attempts)}), flush=True)


if __name__ == "__main__":
    run()
