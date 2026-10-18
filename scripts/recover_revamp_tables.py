"""One bounded, source-only recovery pass for incomplete native tables."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evidence_planner.revamp import expansion
from evidence_planner.revamp.expanded_publication import coverage_rank
from evidence_planner.revamp.fast_provider import FastProvider
from evidence_planner.revamp.source_adapter import read, sha

BASE = Path("data/revamp/full-pilot-v3")
OUT = Path("artifacts/revamp/full-pilot-v3")


class LargerTableBudget(FastProvider):
    def request(self, endpoint, payload, **kwargs):
        # Dense tables previously hit the 10k output cap. Same source schema/validators.
        return super().request(endpoint, payload | {"max_tokens": 30000}, **kwargs)


def run():
    previous = read("data/revamp/full-pilot-v2/manifest.json")
    code = [*previous["bindings"], __file__.split("Group Project/")[-1]]
    expansion.OUT, expansion.CODE, expansion.Voyager = OUT, code, LargerTableBudget
    packs = [read(e["path"]) for e in previous["packs"]]
    old = {e["region_id"]: e for e in previous["outputs"]}
    manifest = {
        **previous,
        "status": "prepared",
        "bindings": {p: sha(p) for p in code},
        "previous_stage": "data/revamp/full-pilot-v2/manifest.json",
        "recovery_policy": {
            "selection": "all partial/quarantined table regions",
            "max_output_tokens": 30000,
            "max_attempts": 2,
            "qa_used": False,
        },
    }
    expansion.atomic_json(BASE / "manifest.json", manifest)

    def process(pack, region):
        rid = region["id"]
        entry = old[rid]
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Previous extraction changed")
        original = read(entry["path"])["result"]
        # Include historical candidates under the exact same frozen source-pack manifest.
        older = Path("artifacts/revamp/full-pilot-v1/results") / (rid + ".json")
        if "-table-" in rid and older.exists():
            prior = read(older)["result"]
            if coverage_rank(prior) > coverage_rank(original):
                original = prior
        retry = (
            "-table-" in rid
            and original["status"] in {"partial", "quarantined"}
            and original.get("quality", {}).get("errors") != ["no_source_grounded_quantities"]
        )
        if retry:
            saved = expansion.run_region(pack, region, {}, allow_requests=True)
            candidate = saved["result"]
            if coverage_rank(original) > coverage_rank(candidate):
                saved = {
                    **saved,
                    "result": original,
                    "recovery_rejected": "prior has better source-checked coverage",
                    "attempt_result": candidate,
                }
        else:
            saved = {"result": original, "reused": entry}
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
    manifest.update(status="staged", outputs=sorted(outputs, key=lambda x: x["region_id"]))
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
