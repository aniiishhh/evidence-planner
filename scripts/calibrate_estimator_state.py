"""Bounded idle-state calibration, followed by untouched remaining QA probes.

The first audit exposed a hot-loop/LLM-gap mismatch. Preserve that failure and
the full original replay; fit state multipliers from TRAIN operations only.
"""

import json
import time
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from refresh_estimator import DESCRIPTOR, OUT, semantic_signature, typed

from evidence_planner.revamp import cost_regression, native_costs
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import read, sha
from evidence_planner.text_indexing import atomic_json


def main():
    root = OUT/'state-v1'
    root.mkdir(parents=True, exist_ok=True)
    api = EvidenceAPI(Path.cwd(), descriptor_path=DESCRIPTOR)
    try:
        model = read(OUT/'model.json')
        base_identity = model['identity']
        api.cost_model = model
        samples = read(OUT/'samples.json')
        rows = [r for r in samples['rows'] if not r['error']]
        vectors = np.load(OUT/'vectors.npz', allow_pickle=False)
        # Freeze calibration population before timings, one systematic small/medium/large
        # predicted-cost example per route. Never select by idle outcomes or QA answers.
        calibration = []
        for route in native_costs.ROUTES:
            candidates = [(r, p) for r in rows if r['split']=='train' for p in r['plans'] if p['id']==route]
            candidates.sort(key=lambda item: (item[1]['median_ms'], item[0]['id']))
            for pos in np.linspace(0, len(candidates)-1, min(3,len(candidates)), dtype=int):
                row, plan = candidates[pos]
                calibration.append({'id': row['id'], 'route': route})
        diagnosed = {c['id'] for c in read(OUT/'idle-audit.json')['cases']}
        test = [r['id'] for r in rows if r['split']=='test' and r['id'] not in diagnosed]
        protocol = {'base_model_sha256': sha(OUT/'model.json'), 'samples_sha256': sha(OUT/'samples.json'),
            'identity': native_costs.identity(api), 'calibration': calibration, 'test': test,
            'idle_seconds': 1.0, 'active_seconds': .05,
            'rule': 'Median multiplicative correction per route, minimum 1; linear transition between 50ms active gap and 1s idle gap. Fit train-only state observations. Remaining held-out queries exclude the diagnostic audit.'}
        if (root/'protocol.json').exists() and read(root/'protocol.json') != protocol:
            raise ValueError('State study changed; preserve existing observations')
        atomic_json(root/'protocol.json', protocol)
        by_id = {r['id']: r for r in rows}
        calibration_rows = read(root/'calibration.json') if (root/'calibration.json').exists() else []
        for i, entry in enumerate(calibration):
            if i<len(calibration_rows):
                continue
            row = by_id[entry['id']]
            q = typed(row)
            vec = vectors[row['vector_key']] if row['vector_key'] else None
            time.sleep(1)
            plans = api.plans(q)
            plan = next(p for p in plans if p['id']==entry['route'])
            result = api.execute(q, plan['id'], vec)
            if semantic_signature(result['signature']) != row['signature']:
                raise ValueError('State calibration changed a physical result')
            calibration_rows.append(entry | {'predicted_ms': plan['estimated_ms'],
                'observed_ms': result['observed_ms'], 'ratio': result['observed_ms']/plan['estimated_ms']})
            atomic_json(root/'calibration.json', calibration_rows)
            print(json.dumps({'phase': 'state_calibration', 'done': i+1, 'total': len(calibration)}), flush=True)
        factors = {route: max(1,median(c['ratio'] for c in calibration_rows if c['route']==route))
                   for route in native_costs.ROUTES if any(c['route']==route for c in calibration_rows)}
        model = model | {'identity': native_costs.identity(api), 'status': 'measured_estimator_state_v1',
            'idle_calibration': {'route_factors': factors, 'active_seconds': .05, 'idle_seconds': 1.0},
            'state_provenance': {'base_identity': base_identity, 'protocol_sha256': sha(root/'protocol.json'),
                                 'calibration_sha256': sha(root/'calibration.json')}}
        atomic_json(root/'model.json', model)
        api.cost_model = model
        checks = read(root/'test.json') if (root/'test.json').exists() else []
        for i, qid in enumerate(test):
            if i<len(checks):
                continue
            row = by_id[qid]
            q = typed(row)
            vec = vectors[row['vector_key']] if row['vector_key'] else None
            routes = [p['id'] for p in row['plans']]
            measured = []
            for route in np.random.default_rng(510+i).permutation(routes):
                time.sleep(1)
                start = perf_counter()
                plans = [p for p in api.plans(q) if p['eligible']]
                planning_ms = (perf_counter()-start)*1000
                plan = next(p for p in plans if p['id']==route)
                result = api.execute(q, route, vec)
                if semantic_signature(result['signature']) != row['signature']:
                    raise ValueError('Post-idle held-out routes disagree')
                base = cost_regression.predict(model, [plan['estimated_work'][f] for f in native_costs.FEATURES])
                measured.append({'id': route, 'predicted_ms': plan['estimated_ms'], 'base_predicted_ms': base,
                    'observed_ms': result['observed_ms'], 'planning_ms': planning_ms})
            chosen = min(measured, key=lambda p: (p['predicted_ms'],p['id']))
            previous = min(measured, key=lambda p: (p['base_predicted_ms'],p['id']))
            fastest = min(measured, key=lambda p: (p['observed_ms'],p['id']))
            checks.append({'id': qid, 'selected': chosen['id'], 'previous': previous['id'], 'fastest': fastest['id'],
                'q_error': max(chosen['predicted_ms']/chosen['observed_ms'], chosen['observed_ms']/chosen['predicted_ms']),
                'previous_q_error': max(previous['base_predicted_ms']/previous['observed_ms'],previous['observed_ms']/previous['base_predicted_ms']),
                'regret': chosen['observed_ms']/fastest['observed_ms'],
                'previous_regret': previous['observed_ms']/fastest['observed_ms'], 'routes': measured})
            atomic_json(root/'test.json', checks)
            print(json.dumps({'phase': 'state_test', 'done': i+1, 'total': len(test)}), flush=True)
        def summarize(previous=False):
            prefix = 'previous_' if previous else ''
            return {'queries': len(checks), 'median_q_error': median(c[prefix+'q_error'] for c in checks),
                    'p95_q_error': float(np.percentile([c[prefix+'q_error'] for c in checks],95)),
                    'within_factor_2': sum(c[prefix+'q_error']<=2 for c in checks),
                    'exact_fastest': sum(c['previous' if previous else 'selected']==c['fastest'] for c in checks),
                    'within_20_percent': sum(c[prefix+'regret']<=1.2 for c in checks),
                    'route_counts': dict(Counter(c['previous' if previous else 'selected'] for c in checks))}
        report = {'protocol': protocol, 'factors': factors, 'before': summarize(True), 'after': summarize(),
                  'qualification': 'One sample per route after one second idle. Untouched remaining scoped QA operations, not new answer questions. No artificial time is included in measurements. Original hot-loop results and failed idle audit are preserved.'}
        atomic_json(root/'report.json', report)
        atomic_json('docs/results/estimator-state-v1.json', report)
        # Activate only a measured improvement; no refit on test results.
        if report['after']['median_q_error'] >= report['before']['median_q_error']:
            raise ValueError('State calibration did not improve held-out predictions')
        atomic_json(native_costs.path(api), model)
        if native_costs.load(api) != model:
            raise ValueError('State model did not load')
        print(json.dumps(report, indent=2), flush=True)
    finally:
        api.close()


if __name__ == '__main__':
    main()
