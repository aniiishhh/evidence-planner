"""Small latency regressions; calibration data only, never QA answers or route quotas."""

import numpy as np
from scipy.optimize import nnls


def predict(model, features):
    x = np.asarray(features, dtype=float)
    if model.get('model_family') == 'context_calibrated_prior_log':
        base = prior_prediction(model['prior'], model['features'], x)
        # Every eligible route receives the SAME source/query context correction.
        # Route ordering remains the prior's; only predicted milliseconds change.
        correction = predict(model['context_model'], x[model['context_indices']])
        return max(.000001, base * correction ** model['shrinkage'])
    if model.get('model_family') == 'extra_trees_log':
        # Portable numerical arrays, not pickle; sklearn is needed only to train.
        x = x.astype(np.float32)
        values = []
        for tree in model['trees']:
            node = 0
            while tree['left'][node] != -1:
                node = (tree['left'][node] if x[tree['feature'][node]] <= tree['threshold'][node]
                        else tree['right'][node])
            values.append(tree['value'][node])
        return float(np.exp(np.clip(np.mean(values), -13, 20)))
    if model.get('model_family') == 'log_ridge':
        n = model['route_features']
        x = np.r_[x[:n], np.log1p(np.maximum(0, x[n:]))] / np.asarray(model['scales'])
        return float(np.exp(np.clip(x @ np.asarray(model['weights']), -13, 20)))
    return max(.000001, float(x @ np.asarray(model['weights'])))


def prior_prediction(prior, feature_names, features):
    """Replay a compatible prior's feature contract and activity correction."""
    values = dict(zip(feature_names, features, strict=True))
    base = predict(prior, [values[f] for f in prior['features']])
    calibration = prior.get('idle_calibration')
    if calibration:
        fraction = min(1, max(0, (values['operator_idle_seconds'] - calibration['active_seconds']) /
                             (calibration['idle_seconds'] - calibration['active_seconds'])))
        route = next((r for r in calibration['route_factors'] if values.get(r) == 1), None)
        base *= 1 + fraction * (calibration['route_factors'].get(route, 1) - 1)
    return float(base)


def fit(plans, features, routes):
    """Two prespecified candidates, with no validation-dependent hyperparameters."""
    x = np.asarray([p['features'] for p in plans], dtype=float)
    y = np.asarray([p['median_ms'] for p in plans], dtype=float)
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError('Calibration needs finite positive measured latencies')
    scales = np.maximum(x.max(axis=0), 1)
    floor = np.zeros(len(features))
    for route in routes:
        values = [p['median_ms'] for p in plans if p['id'] == route]
        if values:
            floor[features.index(route)] = .1 * min(values)
    relative = 1 / np.maximum(y, .1)
    residual, _ = nnls(
        np.vstack([(x / scales) * relative[:, None], np.eye(len(features)) * 1e-6]),
        np.r_[np.maximum(0, y - x @ floor) * relative, np.zeros(len(features))])
    linear = {'model_family': 'nonnegative_linear', 'weights': (residual / scales + floor).tolist(),
              'setup_floors_ms': {route: float(floor[features.index(route)]) for route in routes}}
    n = len(routes)
    logx = np.c_[x[:, :n], np.log1p(np.maximum(0, x[:, n:]))]
    logscales = np.maximum(logx.std(axis=0), 1)
    design = logx / logscales
    penalty = np.ones(len(features))  # Fixed ridge regularization, not a tuning sweep.
    penalty[:n] = .001
    weights = np.linalg.solve(design.T @ design + np.diag(penalty), design.T @ np.log(y))
    logarithmic = {'model_family': 'log_ridge', 'weights': weights.tolist(), 'scales': logscales.tolist(),
                   'route_features': n, 'regularization': 1.0}
    return [linear, logarithmic]
