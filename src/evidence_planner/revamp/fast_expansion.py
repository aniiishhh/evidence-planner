"""New, transport-bound stage; immutable Voyager attempts remain in full-pilot-v1."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evidence_planner.revamp import expansion
from evidence_planner.revamp.fast_provider import MODEL, PROVIDER, FastProvider
from evidence_planner.revamp.source_adapter import read, sha

BASE = Path("data/revamp/full-pilot-v2")
OUT = Path("artifacts/revamp/full-pilot-v2")
ORIGINAL_CODE = list(expansion.CODE)
CODE = [
    *ORIGINAL_CODE,
    __file__.split("Group Project/")[-1],
    "src/evidence_planner/revamp/fast_provider.py",
    "scripts/expand_fast_pilot.py",
]


def run(*, workers=4, limit=None):
    previous = read("data/revamp/full-pilot-v1/manifest.json")
    packs = [read(e["path"]) for e in previous["packs"]]
    # Isolated process configuration, bound below and in each new region identity.
    expansion.OUT, expansion.CODE, expansion.Voyager = OUT, CODE, FastProvider
    reused = {}
    for path in sorted(Path("artifacts/revamp/full-pilot-v1/results").glob("*.json")):
        r = read(path)["result"]
        errors = r.get("quality", {}).get("errors", [])
        retry = r["status"] in {"partial", "partial_structure"} or (
            r["status"] == "quarantined" and errors != ["no_source_grounded_quantities"]
        )
        if not retry:
            reused[r["region_id"]] = {"path": str(path), "sha256": sha(path), "wrapper": True}
    # Also retain original successful three-paper and forward-table outputs not yet staged in v1.
    for source in (
        "data/revamp/reliable-tables-v2/metadata-replay.json",
        "data/revamp/figure-ingestion-v1/manifest.json",
        "data/revamp/reliable-tables-v2/sample-run.json",
    ):
        for e in read(source)["outputs"]:
            if sha(e["path"]) != e["sha256"]:
                raise ValueError("Historical extraction changed")
            r = read(e["path"])
            if r.get("status", "reused_published_table") in {
                "reused_published_table",
                "source_checked_candidate",
                "structured_candidate",
                "source_text_only",
                "excluded_non_evidence",
            }:
                reused.setdefault(r["region_id"], e)
    manifest = {
        "status": "prepared",
        "cohort": previous["cohort"],
        "cohort_sha256": previous["cohort_sha256"],
        "packs": previous["packs"],
        "bindings": {p: sha(p) for p in CODE},
        "transport": {
            "model": MODEL,
            "provider": PROVIDER,
            "reason": "Baseten returned429 on image and two minimal text attempts; explicit DeepInfra route passed image/schema probe",
        },
        "previous_stage": "data/revamp/full-pilot-v1/manifest.json",
    }
    expansion.atomic_json(BASE / "manifest.json", manifest)
    jobs = [(p, r) for p in packs for r in p["regions"]]
    if limit:
        jobs = jobs[:limit]

    def process(pack, region):
        rid = region["id"]
        target = OUT / "results" / (rid + ".json")
        # Reuse the unmodified generic runner with a normalized, hash-bound old result file.
        entry = reused.get(rid)
        normalized = {}
        if entry:
            r = read(entry["path"])
            r = r["result"] if entry.get("wrapper") else r
            r = r | {"status": r.get("status", "reused_published_table")}
            path = OUT / "reused" / (rid + ".json")
            expansion.atomic_json(path, r)
            normalized[rid] = {"path": str(path), "sha256": sha(path), "original": entry}
        saved = expansion.run_region(pack, region, normalized, allow_requests=True)
        if not saved.get("reused"):
            saved["transport"] = manifest["transport"]
            for response in saved["result"].get("saved_responses", []):
                response["logical_model_role"] = response["model"]
                response.update(model=MODEL, provider=PROVIDER)
            expansion.atomic_json(target, saved)
        r = saved["result"]
        return {
            "region_id": rid,
            "path": str(target),
            "sha256": sha(target),
            "status": r["status"],
            "accepted": len(r.get("accepted", [])),
            "reused": bool(saved.get("reused")),
            "requests": len(r.get("saved_responses", [])),
        }

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process, p, r): r["id"] for p, r in jobs}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result | {"done": len(results), "total": len(jobs)}), flush=True)
            expansion.atomic_json(
                OUT / "progress.json",
                {"completed": sorted(results, key=lambda e: e["region_id"]), "total": len(jobs)},
            )
    manifest.update(
        status="staged" if not limit else "partial_probe",
        outputs=sorted(results, key=lambda e: e["region_id"]),
        policy={
            "workers": workers,
            "bounded_requests": "at most two per interpretation stage",
            "questions_in_inference": False,
            "chart_numbers": "stored candidates; numerical indexes disabled",
        },
    )
    expansion.atomic_json(BASE / "manifest.json", manifest)
    return manifest
