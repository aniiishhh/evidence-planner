"""Recover only table requests rejected before inference by the empty-context schema."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evidence_planner.revamp import expansion
from evidence_planner.revamp.expanded_publication import coverage_rank
from evidence_planner.revamp.schema_provider import TableProvider
from evidence_planner.revamp.source_adapter import read, sha

BASE = Path("data/revamp/full-pilot-v4")
OUT = Path("artifacts/revamp/full-pilot-v4")


def run():
    prior_path = "data/revamp/full-pilot-v3/manifest.json"
    prior = read(prior_path)
    if prior["status"] != "staged":
        raise ValueError("Previous bounded recovery is still running")
    code = [
        *prior["bindings"],
        __file__.split("Group Project/")[-1],
        "src/evidence_planner/revamp/schema_provider.py",
    ]
    expansion.OUT, expansion.CODE, expansion.Voyager = OUT, code, TableProvider
    packs = [read(e["path"]) for e in prior["packs"]]
    old = {e["region_id"]: e for e in prior["outputs"]}
    manifest = {
        **prior,
        "status": "prepared",
        "bindings": {p: sha(p) for p in code},
        "previous_stage": prior_path,
        "recovery_policy": {
            "selection": "table requests with all_attempts_failed and no saved provider response",
            "empty_context_schema": "contexts list forced empty; impossible unused enum removed",
            "qa_used": False,
        },
    }
    expansion.atomic_json(BASE / "manifest.json", manifest)

    def process(pack, region):
        rid = region["id"]
        entry = old[rid]
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Previous extraction changed")
        saved = read(entry["path"])
        original = saved["result"]
        failed = saved.get("attempt_result", original)
        retry = (
            "-table-" in rid
            and failed.get("quality", {}).get("errors") == ["all_attempts_failed"]
            and not failed.get("saved_responses")
        )
        if retry:
            attempt = expansion.run_region(pack, region, {}, allow_requests=True)
            if coverage_rank(attempt["result"]) >= coverage_rank(original):
                saved = attempt | {"previous": entry}
            else:
                saved = saved | {"schema_recovery_attempt": attempt}
        target = OUT / "published-results" / (rid + ".json")
        expansion.atomic_json(target, saved)
        result = saved["result"]
        return {
            "region_id": rid,
            "path": str(target),
            "sha256": sha(target),
            "status": result["status"],
            "retried": retry,
            "accepted": len(result.get("accepted", [])),
            "previous_accepted": len(original.get("accepted", [])),
        }

    outputs = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(process, p, r) for p in packs for r in p["regions"]]
        for future in as_completed(futures):
            result = future.result()
            outputs.append(result)
            if result["retried"]:
                print(json.dumps(result), flush=True)
    manifest.update(status="staged", outputs=sorted(outputs, key=lambda e: e["region_id"]))
    expansion.atomic_json(BASE / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "done": len(outputs),
                "retried": sum(e["retried"] for e in outputs),
                "additional_source_values": sum(e["accepted"] - e["previous_accepted"] for e in outputs),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    run()
