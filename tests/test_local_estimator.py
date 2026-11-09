"""Local calibration must not learn from held-out timings or force route quotas."""

import importlib.util
import json
from pathlib import Path

import pytest

from evidence_planner.revamp import native_costs


@pytest.fixture
def study(monkeypatch):
    scripts = Path(__file__).parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('local_estimator_study', scripts / 'calibrate_local_estimator.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_local_case_selection_is_deterministic_balanced_and_deduplicated(study):
    cases = []
    for split in ('train', 'tune', 'test'):
        for family in ('numerical', 'semantic', 'hybrid'):
            for i in range(5):
                cases.append({'id': f'{split}:{family}:{i}', 'split': split,
                              'type': 'Step' if family == 'numerical' else 'RetrievalQuery',
                              'query': {'kind': family, 'scope': f'{split}:{i}'}, 'vector_key': None})
    result = study.select_cases(cases, 18)
    assert result == study.select_cases(list(reversed(cases)), 18)
    assert len(result) == 18
    assert {r['split'] for r in result} == {'train', 'tune', 'test'}
    assert {r['query']['kind'] for r in result} == {'numerical', 'semantic', 'hybrid'}
    assert len(study.select_cases(cases + cases, 100)) == 45


def rows():
    result = []
    for split in ('train', 'tune', 'test'):
        for count in (1, 4, 20, 80):
            plans = []
            for route in ('N_POST', 'N_ORDER'):
                features = [0.] * len(native_costs.FEATURES)
                features[native_costs.FEATURES.index(route)] = 1
                features[native_costs.FEATURES.index('posted' if route == 'N_POST' else 'covered')] = count
                plans.append({'id': route, 'features': features,
                              'median_ms': (.5 if route == 'N_POST' else 1.) + count * .1})
            result.append({'split': split, 'plans': plans})
    return result


def test_heldout_timings_cannot_choose_or_train_local_model(study):
    samples = rows()
    first, scores = study.fit_models(samples)
    for row in samples:
        if row['split'] == 'test':
            for plan in row['plans']:
                plan['median_ms'] *= 10000
    second, changed_scores = study.fit_models(samples)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert scores == changed_scores


def test_route_summary_uses_lowest_prediction_and_reports_expensive_misses(study):
    row = {'plans': [{'id': 'P05', 'median_ms': 10.}, {'id': 'P06', 'median_ms': 1.}]}
    score = study.summarize([row], lambda p: .5 if p['id'] == 'P05' else 2.)
    assert score['selected_routes'] == {'P05': 1}
    assert score['fastest_routes'] == {'P06': 1}
    assert score['selected_total_ms'] == 10
    assert score['fastest_total_ms'] == 1
    assert score['within_20_percent'] == 0


def test_reference_scan_cannot_win_normal_execution_with_an_untrained_zero_estimate():
    from evidence_planner.revamp.grounded_runtime import select_primary_plan

    plans = [{'id': 'N_SCAN', 'eligible': True, 'estimated_cost_units': 0},
             {'id': 'N_POST', 'eligible': True, 'estimated_cost_units': 2},
             {'id': 'N_ORDER', 'eligible': True, 'estimated_cost_units': 3}]
    assert select_primary_plan(plans)['id'] == 'N_POST'
    assert plans[0]['eligible']  # Still available for explicit comparison mode.
    with pytest.raises(ValueError, match='No eligible primary'):
        select_primary_plan(plans[:1])


def test_unmeasured_reference_route_has_no_fitted_time_but_remains_executable(monkeypatch):
    from types import SimpleNamespace

    from evidence_planner.revamp import cost_features
    from evidence_planner.revamp.grounded_runtime import EvidenceAPI
    from evidence_planner.revamp.logical import RetrievalQuery

    api = EvidenceAPI.__new__(EvidenceAPI)
    api.cost_model = {'calibrated_routes': ['P05_POST', 'P06_POST']}
    api.vectors = SimpleNamespace(records=[])
    monkeypatch.setattr(cost_features, 'retrieval_profile', lambda *args: {})
    monkeypatch.setattr(native_costs, 'work', lambda *args, **kwargs: {})
    monkeypatch.setattr(native_costs, 'estimate', lambda *args, **kwargs: 2.)
    plans = {p['id']: p for p in api.plans(RetrievalQuery(question='linked evidence', kind='hybrid'))}
    assert plans['P05_POST']['estimated_ms'] == 2.
    assert plans['P05_SCAN']['eligible']
    assert plans['P05_SCAN']['estimated_cost_units'] is None
    assert 'estimated_ms' not in plans['P05_SCAN']
    assert plans['P05_SCAN']['estimate_status'] == 'not_calibrated_for_this_route'
