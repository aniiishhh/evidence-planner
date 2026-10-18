"""One scale pass: SQLite correctness, then fixed cost calibration/validation."""

import argparse
import json
from pathlib import Path

from check_revamp_mocks import check

from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.native_costs import calibrate
from evidence_planner.revamp.source_adapter import read
from evidence_planner.text_indexing import atomic_json


def run(descriptors):
    target = Path("artifacts/revamp/scale-evaluation.json")
    reports = read(target) if target.exists() else []
    for descriptor in descriptors:
        correctness = check(descriptor) if "mock-aligned" in descriptor else None
        api = EvidenceAPI(Path.cwd(), descriptor_path=descriptor)
        try:
            costs = calibrate(api, repetitions=3)
            report = {"descriptor": descriptor, "correctness": correctness, "costs": costs}
            reports.append(report)
            print(json.dumps({"descriptor": descriptor, "sql_cases": correctness["passed"] if correctness else None,
                              "routes": costs["routes"], "within_20_percent": costs["within_20_percent"],
                              "validation_queries": costs["validation_queries"],
                              "median_regret": costs["median_regret_ratio"],
                              "median_prediction_ratio_error": costs["median_prediction_ratio_error"]}), flush=True)
        finally:
            api.close()
        atomic_json(target, reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("descriptors", nargs="+")
    run(p.parse_args().descriptors)
