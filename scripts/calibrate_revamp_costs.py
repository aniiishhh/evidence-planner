"""One generation-bound operator calibration/validation pass; no model calls."""

import json

from evidence_planner.revamp.costs import calibrate
from evidence_planner.revamp.runtime import PilotAPI

if __name__ == "__main__":
    api = PilotAPI(".")
    try:
        r = calibrate(api)
        print(
            json.dumps(
                {
                    k: r[k]
                    for k in (
                        "generation_id",
                        "calibration_queries",
                        "validation_queries",
                        "routes",
                        "within_20_percent",
                        "median_regret_ratio",
                    )
                }
            )
        )
    finally:
        api.close()
