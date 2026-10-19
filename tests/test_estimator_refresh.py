"""Cost-only changes must preserve portable predictions and evaluation isolation."""

import numpy as np

from evidence_planner.revamp.cost_regression import predict


def test_portable_tree_uses_float32_splits_and_log_mean():
    tree = {'left': [1, -1, -1], 'right': [2, -1, -1], 'feature': [0, -2, -2],
            'threshold': [2.0, -2.0, -2.0], 'value': [0, np.log(3), np.log(12)]}
    model = {'model_family': 'extra_trees_log', 'trees': [tree, tree]}
    assert np.isclose(predict(model, [2]), 3)
    assert np.isclose(predict(model, [2.01]), 12)


def test_legacy_regression_prediction_is_unchanged():
    assert predict({'model_family': 'nonnegative_linear', 'weights': [2, 3]}, [4, 5]) == 23
    model = {'model_family': 'log_ridge', 'route_features': 1, 'scales': [1, 1], 'weights': [1, 2]}
    assert np.isclose(predict(model, [1, 3]), np.e * 16)


def test_refresh_split_groups_entire_papers():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location('refresh_estimator', Path('scripts/refresh_estimator.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.split(['paper:a', 'paper:b']) == module.split(['paper:b', 'paper:a'])
    assert module.split(['paper:a']) in {'train', 'tune', 'test'}


def test_portable_forest_matches_training_library():
    import pytest

    pytest.importorskip('sklearn')
    from sklearn.ensemble import ExtraTreesRegressor

    rng = np.random.default_rng(510)
    x = rng.normal(size=(50, 4))
    y = x[:, 0]**2 + x[:, 2]
    forest = ExtraTreesRegressor(n_estimators=4, min_samples_leaf=2, random_state=510).fit(x, y)
    model = {'model_family': 'extra_trees_log', 'trees': [
        {'left': e.tree_.children_left.tolist(), 'right': e.tree_.children_right.tolist(),
         'feature': e.tree_.feature.tolist(), 'threshold': e.tree_.threshold.tolist(),
         'value': e.tree_.value[:, 0, 0].tolist()} for e in forest.estimators_]}
    probes = rng.normal(size=(12, 4))
    assert np.allclose(np.log([predict(model, p) for p in probes]), forest.predict(probes))


def test_idle_correction_uses_elapsed_activity_and_preserves_hot_estimates(monkeypatch):
    from types import SimpleNamespace

    from evidence_planner.revamp import cost_regression, native_costs

    api = SimpleNamespace(cost_model={'idle_calibration': {'route_factors': {'P05': 4},
        'active_seconds': .05, 'idle_seconds': 1.0}}, _last_operator_finished=10.0)
    monkeypatch.setattr(cost_regression, 'predict', lambda *args: 2.0)
    work = dict.fromkeys(native_costs.FEATURES, 0)
    monkeypatch.setattr(native_costs, 'perf_counter', lambda: 10.02)
    assert native_costs.estimate(api, None, 'P05', features=work) == 2
    monkeypatch.setattr(native_costs, 'perf_counter', lambda: 11.1)
    assert native_costs.estimate(api, None, 'P05', features=work) == 8
    assert native_costs.estimate(api, None, 'P06', features=work) == 2


def test_float32_export_floor_preserves_threshold_boundary():
    # A double split just below 2 must route the float32 value 2 to the right.
    # Flooring the serialized threshold prevents NumPy promotion rounding it up.
    t = float(np.nextafter(np.float32(2), np.float32(-np.inf)))
    model = {'model_family': 'extra_trees_log', 'trees': [{
        'left': [1,-1,-1], 'right': [2,-1,-1], 'feature': [0,-2,-2],
        'threshold': [t,-2,-2], 'value': [0,np.log(3),np.log(12)]}]}
    assert np.isclose(predict(model, [2]),12)
