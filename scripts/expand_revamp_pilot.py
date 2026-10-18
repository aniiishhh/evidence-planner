"""Resume ingestion of all frozen pilot papers; no model calls without --run."""

import argparse
import json

from evidence_planner.revamp.expansion import prepare, run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--run", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if not 1 <= a.workers <= 4:
        p.error("Use 1–4 bounded workers")
    report = prepare() if a.prepare else run(allow_requests=a.run, workers=a.workers)
    print(
        json.dumps(
            {
                "status": report["status"],
                "papers": len(report["packs"]),
                "outputs": len(report.get("outputs", [])),
            }
        ),
        flush=True,
    )
