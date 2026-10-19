"""Delete retired pre-revamp materializations, with active-generation safeguards."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from evidence_planner.revamp.publication import verify_generation
from evidence_planner.revamp.source_adapter import read
from evidence_planner.text_indexing import atomic_json


def cleanup(apply=False):
    root = Path.cwd().resolve()
    active = read(root / "artifacts/revamp/active.json")
    descriptor = read(root / active["descriptor"])
    verify_generation(descriptor)
    generation = root / descriptor["path"]
    manifest = read(generation / "manifest.json")
    protected = {(root / p).resolve() for p in manifest["bindings"]}
    protected.update({generation.resolve(), (root / active["descriptor"]).resolve()})
    # These are legacy materializations, NOT revamp generations, PDFs, layouts,
    # inference caches or schema-aligned mock stores.
    candidates = [root / "data/indexes", root / "data/generated"]
    tracked = subprocess.check_output(["git", "ls-files", "-z"], text=True).split("\0")
    tracked = {(root / p).resolve() for p in tracked if p}
    outputs = []
    for path in candidates:
        if not path.exists():
            continue
        resolved = path.resolve()
        if path.is_symlink() or resolved != path or not resolved.is_relative_to(root / "data"):
            raise ValueError("Unexpected cleanup target")
        if any(p == resolved or p.is_relative_to(resolved) for p in protected | tracked):
            raise ValueError("Cleanup would remove an active binding or tracked source")
        size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())
        outputs.append({"path": str(path.relative_to(root)), "bytes": size,
                        "reason": "retired_pre_revamp_materialization", "deleted": apply})
    report = {"mode": "apply" if apply else "dry_run", "active_generation": descriptor["generation_id"],
              "candidates": outputs, "bytes": sum(r["bytes"] for r in outputs),
              "preserved": ["data/revamp", "data/corpus", "data/pilot", "data/extracted", "data/cache",
                            "src", "scripts", "tests", "docs", "artifacts"],
              "qualification": "Legacy dataset replay requires rebuilding deleted materializations. Revamp canonical data, models, mocks, source PDFs and frozen results are retained."}
    if apply:
        # Save the deletion ledger before performing any removal.
        destination = root / "artifacts/revamp/corpus-v1/cleanup.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(destination, report)
        for entry in outputs:
            shutil.rmtree(root / entry["path"])
        verify_generation(descriptor)
        report["active_generation_verified_after"] = True
        atomic_json(destination, report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    cleanup(parser.parse_args().apply)
