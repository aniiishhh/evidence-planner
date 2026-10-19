"""Offline showcase audit: up to two actual operations per selected route, no fitting."""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from unittest.mock import patch

import httpx
import numpy as np
from refresh_estimator import semantic_signature, typed

from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

ROOT = Path('artifacts/revamp/accuracy-routing-v2')


def main():
    paired = ROOT/'paired'
    read(paired/'complete.json')
    manifest, workload = read(paired/'manifest.json'), read(ROOT/'workload.json')
    if any(sha(p) != value for p, value in manifest['code'].items()):
        raise ValueError('Code changed after paired QA')
    counts, cases = Counter(), []
    for qid in sorted(workload['showcase_ids'], key=digest):
        name = digest(qid)[:20]+'.json'
        saved = read(paired/'engine'/name)
        main_routes = {s['selected'] for s in saved['response'].get('steps', [])}
        seen = set()
        # Prefer later answer execution over preceding catalog nominations.
        for index, op in reversed(list(enumerate(saved['operations']))):
            route = op['selected']
            if route not in main_routes or counts[route] >= 2 or route in seen:
                continue
            cases.append({'id': qid+f':op{index}', 'question_id': qid, 'kind': saved['kind'],
                          'operation': op, 'vector_path': str(paired/'vectors/engine'/name.replace('.json','.npz'))})
            counts[route] += 1
            seen.add(route)
    protocol = {'policy': 'Up to two actual showcase answer-route operations per chosen route, stable hash order, '
                'without answer grades or fastest timings. Two measurements per eligible alternative in reversed order; '
                'one second idle outside timers. Offline cached vectors. No fitting, forced routing or score retries.',
                'cases': cases, 'manifest_sha256': sha(paired/'manifest.json'), 'script_sha256': sha(__file__)}
    path = ROOT/'audit-workload.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('Frozen audit changed')
    atomic_json(path, protocol)
    api = EvidenceAPI(Path.cwd(), descriptor_path='data/revamp/corpus-v1/searchable.json', verify=False)
    if not api.cost_model:
        raise ValueError('Calibrated estimator missing')
    try:
        with patch.object(httpx.Client, 'send', side_effect=RuntimeError('Offline audit')):
            for case in cases:
                target = ROOT/'audit'/(digest(case['id'])[:20]+'.json')
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    continue
                op = case['operation']
                try:
                    query, vector = typed(op), None
                    if op['vector_key']:
                        with np.load(case['vector_path'], allow_pickle=False) as arrays:
                            vector = arrays[op['vector_key']]
                    routes = [p['id'] for p in api.plans(query) if p['eligible']]
                    observations, predictions, signatures = defaultdict(list), {}, []
                    for order in [routes, list(reversed(routes))]:
                        for route in order:
                            time.sleep(1)
                            plans = api.plans(query)
                            predictions[route] = next(p['estimated_ms'] for p in plans if p['id']==route)
                            result = api.execute(query, route, vector)
                            observations[route].append(result['observed_ms'])
                            signatures.append(semantic_signature(result['signature']))
                    if len(set(signatures)) != 1:
                        raise ValueError('Equivalent routes disagree')
                    actual = {r:median(v) for r,v in observations.items()}
                    chosen, fastest = op['selected'], min(actual,key=actual.get)
                    output = {'id': case['id'], 'kind': case['kind'], 'status': 'ok', 'selected': chosen,
                        'fastest': fastest, 'predictions_ms': predictions, 'observations_ms': actual,
                        'samples_ms': dict(observations), 'regret': actual[chosen]/actual[fastest],
                        'q_error': max(actual[chosen]/predictions[chosen], predictions[chosen]/actual[chosen]),
                        'equivalent_outputs': True}
                except Exception as exc:
                    output = {'id': case['id'], 'kind': case['kind'], 'status': 'error',
                              'error_type': type(exc).__name__, 'message': str(exc)[:200]}
                atomic_json(target, output)
                print(json.dumps(output),flush=True)
    finally:
        api.close()
    rows = [read(p) for p in sorted((ROOT/'audit').glob('*.json'))]
    ok = [r for r in rows if r['status']=='ok']
    report = {'policy': protocol['policy'], 'cases': rows, 'operations':len(ok),
        'exact_fastest':sum(r['selected']==r['fastest'] for r in ok),
        'within_20_percent':sum(r['regret']<=1.2 for r in ok),
        'median_prediction_factor':median(r['q_error'] for r in ok) if ok else None,
        'errors':len(rows)-len(ok)}
    atomic_json('docs/results/accuracy-routing-audit-v2.json',report)


if __name__ == '__main__':
    main()
