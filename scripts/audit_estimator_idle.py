"""One bounded check for the CPU/cache idle state between LLM-assisted requests."""

import json
import time
from statistics import median

import numpy as np

from evidence_planner.revamp.source_adapter import read
from evidence_planner.text_indexing import atomic_json


def audit(api):
    # Reuse the already loaded API before the text baseline starts; no concurrent workloads.
    from refresh_estimator import OUT, semantic_signature, typed

    target = OUT/'idle-audit.json'
    if target.exists():
        return read(target)
    sample = read(OUT/'samples.json')
    eligible = [r for r in sample['rows'] if r['split']=='test' and not r['error']]
    chosen = [eligible[i] for i in np.linspace(0, len(eligible)-1, min(20, len(eligible)), dtype=int)]
    by_id = {r['id']: r for r in sample['rows']}
    demonstration = read(OUT/'demonstration-runtime.json')
    seen = set()
    for case in demonstration['cases']:
        if case['selected'] not in seen:
            chosen.append(by_id[case['id']])
            seen.add(case['selected'])
    vectors = np.load(OUT/'vectors.npz', allow_pickle=False)
    if not api.cost_model or api.cost_model.get('status') != 'measured_estimator_refresh_v1':
        raise ValueError('The improved runtime model did not load')
    checks = []
    for row in chosen:
        q = typed(row)
        vec = vectors[row['vector_key']] if row['vector_key'] else None
        time.sleep(1)  # Outside timers; represents inference/network gaps, never added to route cost.
        plans = [p for p in api.plans(q) if p['eligible']]
        best = min(plans, key=lambda p: (p['estimated_cost_units'], p['id']))
        result = api.execute(q, best['id'], vec)
        if semantic_signature(result['signature']) != row['signature']:
            raise ValueError('Idle-state result changed')
        predicted, observed = best['estimated_ms'], result['observed_ms']
        checks.append({'id': row['id'], 'track': row['track'], 'selected': best['id'],
                       'predicted_ms': predicted, 'observed_ms': observed,
                       'q_error': max(predicted/observed, observed/predicted)})
    report = {'policy': 'One prespecified post-idle check: 20 systematic held-out QA probes plus one curated example per route. One second idle before planning/execution, outside timers. No fitting or model selection uses this check.',
        'cases': checks, 'queries': len(checks), 'median_q_error': median(c['q_error'] for c in checks),
        'p95_q_error': float(np.percentile([c['q_error'] for c in checks],95)),
        'within_factor_2': sum(c['q_error']<=2 for c in checks)}
    atomic_json(target, report)
    print(json.dumps({'idle_audit': {k:v for k,v in report.items() if k!='cases'}}), flush=True)
    return report
