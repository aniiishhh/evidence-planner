from copy import deepcopy

import numpy as np

from evidence_planner.revamp.bounded_costs import fit
from evidence_planner.revamp.native_costs import FEATURES


def test_validation_timings_cannot_change_fit():
    def plan(rows, ms):
        features = np.zeros(len(FEATURES))
        features[FEATURES.index("N_POST")] = 1
        features[FEATURES.index("posted")] = rows
        return {"id": "N_POST", "features": features.tolist(), "median_ms": ms}

    samples = [
        {
            "rows": [
                {"split": "calibration", "plans": [plan(1, 0.5), plan(10, 2.0)]},
                {"split": "validation", "plans": [plan(5, 0.9)]},
            ]
        }
    ]
    first, _ = fit(samples)
    altered = deepcopy(samples)
    altered[0]["rows"][1]["plans"][0]["median_ms"] = 100000
    second, _ = fit(altered)
    assert np.array_equal(first, second)
    assert np.all(first >= 0) and np.isfinite(first).all()
