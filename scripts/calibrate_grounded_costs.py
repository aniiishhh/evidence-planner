"""Fit and validate costs for the active generation's actual grounded operators."""

import json
from pathlib import Path

from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.native_costs import calibrate

if __name__ == "__main__":
    api = EvidenceAPI(Path.cwd())
    try:
        report = calibrate(api)
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "identity",
                        "calibration_queries",
                        "validation_queries",
                        "routes",
                        "within_20_percent",
                        "median_regret_ratio",
                        "qualification",
                    )
                }
            ),
            flush=True,
        )
    finally:
        api.close()
