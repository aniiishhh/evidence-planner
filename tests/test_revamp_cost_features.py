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


def test_retrieval_profile_estimates_distinct_region_occupancy_and_real_posting_fanout():
    from types import SimpleNamespace

    from evidence_planner.revamp.cost_features import retrieval_profile
    from evidence_planner.revamp.logical import RetrievalQuery
    api = SimpleNamespace(
        native=SimpleNamespace(source_bytes={'region:a': 100}), chart_fact_counts={'region:a': 3},
        region_sizes={'region:a': 90}, region_record_bytes={'region:a': 9000},
        region_measurement_counts={'region:a': 20}, region_measurement_bytes={'region:a': 2000},
        vector_cost_stats={str(i): {'parent_bytes': 50, 'regions': ['region:a'], 'figure': True}
                           for i in range(10)})
    q = RetrievalQuery(question='probe', kind='hybrid', limit=8)
    profile = retrieval_profile(api, q, list(api.vector_cost_stats))
    assert profile['join_regions'] == 1 and profile['join_postings'] == 90
    assert profile['join_measurements'] == 20 and profile['source_bytes'] == 100
    assert profile['chart_facts'] == 3 and profile['parents_bytes'] == 400


def test_planning_computes_each_route_once_and_shares_eligible_metadata(monkeypatch):
    from types import SimpleNamespace

    from evidence_planner.revamp import cost_features, native_costs
    from evidence_planner.revamp.grounded_runtime import EvidenceAPI
    from evidence_planner.revamp.logical import RetrievalQuery
    calls = []
    api = SimpleNamespace(cost_model=None, eligible_vectors=lambda q: calls.append('eligible') or [])
    profile = {'eligible': 0}
    monkeypatch.setattr(cost_features, 'retrieval_profile', lambda *a: profile)
    def work(api, q, route, *, profile=None):
        assert profile is not None
        calls.append(route)
        return dict.fromkeys(FEATURES, 0)
    monkeypatch.setattr(native_costs, 'work', work)
    plans = EvidenceAPI.plans(api, RetrievalQuery(question='probe', kind='semantic'))
    assert len(plans) == 2 and calls == ['eligible', 'P05', 'P06']


def test_test_timings_cannot_change_model_or_tuning_selection():
    from evidence_planner.revamp.planner_study import choose_model
    def row(split, n):
        plans = []
        for route, scale in [('N_POST', 1), ('N_ORDER', .5)]:
            vector = dict.fromkeys(FEATURES, 0)
            vector[route] = 1
            vector['posted' if route == 'N_POST' else 'covered'] = n
            plans.append({'id': route, 'features': [vector[f] for f in FEATURES], 'median_ms': .2 + n*scale})
        return {'id': str(n), 'family': 'numerical', 'split': split, 'plans': plans}
    samples = [{'rows': [row('calibration', n) for n in [1, 3, 10, 30]]
                        + [row('tuning', 5), row('test', 20)]}]
    model, selection = choose_model(samples)
    changed = deepcopy(samples)
    for p in changed[0]['rows'][-1]['plans']:
        p['median_ms'] = 10000000
    second, other = choose_model(changed)
    assert model == second and selection == other


def test_result_assembly_is_included_in_public_operator_timing(monkeypatch):
    from evidence_planner.revamp import grounded_runtime
    from evidence_planner.revamp.grounded_runtime import EvidenceAPI
    from evidence_planner.revamp.logical import RetrievalQuery
    clock = iter([1.0, 1.006])
    monkeypatch.setattr(grounded_runtime, 'perf_counter', lambda: next(clock))
    monkeypatch.setattr(grounded_runtime.semantic_ops, 'execute', lambda *a: {'observed_ms': 3})
    result = EvidenceAPI.execute(None, RetrievalQuery(question='probe', kind='semantic'), 'P05', None)
    assert abs(result['observed_ms'] - 6) < .0001
    assert abs(result['result_overhead_ms'] - 3) < .0001
