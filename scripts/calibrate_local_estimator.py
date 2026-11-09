"""Measure and calibrate local routes without inference or changing frozen studies.

Uses source-grouped captured programs/vectors, not QA answers. Models are fitted
on train, chosen on tune, and assessed once on test. The older machine's model
is a reference only; it is never rebound to this environment without measuring.
"""

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from http.server import ThreadingHTTPServer
from pathlib import Path
from statistics import median
from unittest.mock import patch

import faiss
import numpy as np
from improve_estimator_v2 import fit_forest
from refresh_estimator import typed

from evidence_planner.revamp import cost_regression, native_costs
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.http import make_handler
from evidence_planner.revamp.presentation import PRIMARY_ROUTES
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

WORKLOAD = Path('artifacts/revamp/estimator-choice-v2/workload.json')
REFERENCE = Path('artifacts/revamp/final-demo-v1/baseline-cost-model.json')


def select_cases(cases, limit):
    """Balanced physical coverage chosen before any local timing is observed."""
    buckets = defaultdict(list)
    seen = set()
    for case in sorted(cases, key=lambda c: digest(c['id'])):
        fingerprint = digest([case['type'], case['query'], case['vector_key']])
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        family = 'numerical' if case['type'] == 'Step' else case['query']['kind']
        buckets[(case['split'], family)].append(case)
    selected = []
    for index in range(max(map(len, buckets.values()))):
        for key in sorted(buckets):
            if index < len(buckets[key]):
                selected.append(buckets[key][index] | {'local_idle_probe': index < 2})
                if len(selected) == limit:
                    return selected
    return selected


def summarize(rows, predictor):
    errors, regrets, selected_times, best_times = [], [], [], []
    selected_routes, fastest_routes = Counter(), Counter()
    for row in rows:
        predictions = {p['id']: predictor(p) for p in row['plans']}
        chosen = min(row['plans'], key=lambda p: (predictions[p['id']], p['id']))
        fastest = min(row['plans'], key=lambda p: (p['median_ms'], p['id']))
        selected_routes[chosen['id']] += 1
        fastest_routes[fastest['id']] += 1
        regrets.append(chosen['median_ms'] / fastest['median_ms'])
        selected_times.append(chosen['median_ms'])
        best_times.append(fastest['median_ms'])
        for plan in row['plans']:
            predicted = predictions[plan['id']]
            errors.append(max(predicted / plan['median_ms'], plan['median_ms'] / predicted))
    return {'cases': len(rows), 'route_observations': len(errors),
            'median_prediction_factor': median(errors),
            'p95_prediction_factor': float(np.percentile(errors, 95)),
            'fastest': sum(r <= 1.00000001 for r in regrets),
            'within_20_percent': sum(r <= 1.2 for r in regrets),
            'median_regret': median(regrets), 'p95_regret': float(np.percentile(regrets, 95)),
            'selected_total_ms': sum(selected_times), 'fastest_total_ms': sum(best_times),
            'selected_routes': dict(selected_routes), 'fastest_routes': dict(fastest_routes)}


def fit_models(rows):
    observations = [dict(id=p['id'], features=p['features'], median_ms=p['median_ms'])
                    for r in rows if r['split'] == 'train' for p in r['plans']]
    models = cost_regression.fit(observations, native_costs.FEATURES, native_costs.ROUTES)
    models.append(fit_forest([p['features'] for p in observations],
                            np.log([p['median_ms'] for p in observations]), min_samples_leaf=4))
    tuning = [r for r in rows if r['split'] == 'tune']
    scores = []
    for model in models:
        score = summarize(tuning, lambda p: cost_regression.predict(model, p['features']))
        # Fixed objective; no test observations select a family or parameters.
        loss = (math.log(score['median_prediction_factor'])
                + math.log(score['selected_total_ms'] / score['fastest_total_ms']))
        scores.append({'model_family': model['model_family'], 'loss': loss, 'metrics': score})
    winner = min(range(len(models)), key=lambda i: scores[i]['loss'])
    return models[winner], scores


def calibrate(api, output, max_cases, repetitions):
    output.mkdir(parents=True, exist_ok=True)
    cases = select_cases(read(WORKLOAD)['cases'], max_cases)
    protocol = {'identity': native_costs.identity(api), 'workload_sha256': sha(WORKLOAD),
                'reference_sha256': sha(REFERENCE), 'script_sha256': sha(__file__),
                'generation_verification': getattr(api, 'local_verification', 'full'),
                'features': list(native_costs.FEATURES), 'repetitions': repetitions,
                'cases': cases, 'idle_seconds': 1.0,
                'policy': 'Fixed source-group splits inherited from the captured workload. '
                          'No inference, QA labels, retries based on timing, or route quotas. '
                          'Three train/tune-selected families; test is not used for selection.'}
    path = output / 'protocol.json'
    if path.exists() and read(path) != protocol:
        raise ValueError('Protocol changed; use a new output directory')
    atomic_json(path, protocol)
    sample_path = output / 'samples.json'
    saved = read(sample_path) if sample_path.exists() else {'protocol_sha256': sha(path), 'rows': [], 'errors': []}
    if saved['protocol_sha256'] != sha(path):
        raise ValueError('Samples belong to a different local protocol')
    done = {(r['id'], r['state']) for r in [*saved['rows'], *saved['errors']]}
    api.cost_model = None
    for case in cases:
        q = typed(case)
        vector = None
        if case['vector_key']:
            with np.load(case['vector_path'], allow_pickle=False) as vectors:
                vector = vectors[case['vector_key']].copy()
        for state in ('warm', 'idle') if case['local_idle_probe'] else ('warm',):
            if (case['id'], state) in done:
                continue
            gap = 1.0 if state == 'idle' else 0.0
            with patch.object(native_costs, 'runtime_state', lambda _: {'operator_idle_seconds': gap}):
                plans = [p for p in api.plans(q) if p['eligible'] and p['id'] in PRIMARY_ROUTES]
            expected, samples = None, defaultdict(list)
            try:
                for repeat in range(repetitions):
                    order = sorted(plans, key=lambda p: digest([case['id'], state, repeat, p['id']]))
                    for plan in order:
                        if state == 'idle':
                            time.sleep(1)
                        result = api.execute(q, plan['id'], vector)
                        signature = digest(result['signature'])
                        if expected is not None and signature != expected:
                            raise ValueError('Equivalent routes returned different outputs')
                        expected = signature
                        samples[plan['id']].append(result['observed_ms'])
                row = {k: case[k] for k in ('id', 'split', 'group', 'type')}
                row.update(state=state, signature=expected, plans=[{
                    'id': p['id'], 'features': [p['estimated_work'][f] for f in native_costs.FEATURES],
                    'work_estimate': p['estimated_cost_units'], 'samples_ms': samples[p['id']],
                    'median_ms': median(samples[p['id']])} for p in plans])
                saved['rows'].append(row)
            except ValueError as error:
                saved['errors'].append({'id': case['id'], 'state': state, 'reason': str(error)[:200]})
            atomic_json(sample_path, saved)
            print(json.dumps({'measured': len(saved['rows']), 'refused': len(saved['errors']),
                              'case': case['id'], 'state': state}), flush=True)
    rows = saved['rows']
    if any(not any(r['split'] == split for r in rows) for split in ('train', 'tune', 'test')):
        raise ValueError('Need successful observations in all source-group splits')
    model, tuning = fit_models(rows)
    reference = read(REFERENCE)
    if reference['features'] != list(native_costs.FEATURES):
        raise ValueError('Reference feature contract changed')
    report = {'protocol_sha256': sha(path), 'samples_sha256': sha(sample_path),
              'identity': native_costs.identity(api), 'model_family': model['model_family'],
              'tuning': tuning, 'refused': saved['errors'], 'splits': {}}
    for split in ('train', 'tune', 'test'):
        subset = [r for r in rows if r['split'] == split]
        report['splits'][split] = {
            'local_model': summarize(subset, lambda p: cost_regression.predict(model, p['features'])),
            'old_machine_reference': summarize(subset, lambda p: cost_regression.predict(reference, p['features'])),
            'unfitted_route_selection': summarize(subset, lambda p: p['work_estimate'])}
        # Work units are not time predictions; omit their meaningless q-errors.
        for key in ('median_prediction_factor', 'p95_prediction_factor'):
            report['splits'][split]['unfitted_route_selection'].pop(key)
    test = report['splits']['test']
    report['activation_eligible'] = (
        test['local_model']['median_prediction_factor'] < test['old_machine_reference']['median_prediction_factor']
        and test['local_model']['selected_total_ms'] <= 1.05 * test['unfitted_route_selection']['selected_total_ms'])
    report['qualification'] = ('Local physical replay on captured programs, not new answer accuracy or an independent '
        'blind test of the older prior. Resident indexes, warm and one-second-gap states; database time only. '
        'State samples/repetitions stay in one source split. The old model is a noncompatible reference only.')
    model.update(identity=native_costs.identity(api), features=list(native_costs.FEATURES),
                 calibrated_routes=sorted({p['id'] for r in rows if r['split'] == 'train' for p in r['plans']}),
                 status='measured_local_estimator', local_provenance={
                     'protocol_sha256': sha(path), 'samples_sha256': sha(sample_path)})
    atomic_json(output / 'model.json', model)
    atomic_json(output / 'report.json', report)
    return model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-cases', type=int, default=120)
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--activate', action='store_true')
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--reuse-verified-generation', action='store_true',
                        help='Reuse an unchanged generation already fully verified locally; recheck pinned manifest/ready hashes')
    args = parser.parse_args()
    if args.max_cases < 18 or args.repetitions < 2:
        parser.error('Use at least 18 cases and two repetitions')
    faiss.omp_set_num_threads(4)
    if args.reuse_verified_generation:
        descriptor = read('data/revamp/corpus-v1/searchable.json')
        generation = Path(descriptor['path'])
        for name, field in (('manifest.json', 'manifest_sha256'), ('ready.json', 'ready_sha256')):
            if sha(generation / name) != descriptor[field]:
                raise ValueError('Pinned generation manifest or ready marker changed')
    api = EvidenceAPI(Path.cwd(), descriptor_path='data/revamp/corpus-v1/searchable.json',
                      verify=not args.reuse_verified_generation)
    api.local_verification = ('pinned_manifests_after_prior_full_local_verification'
                              if args.reuse_verified_generation else 'full')
    try:
        model, report = calibrate(api, args.output_dir, args.max_cases, args.repetitions)
        if args.activate or args.serve:
            if not report['activation_eligible']:
                raise ValueError('Held-out activation checks failed; measurements and candidate retained')
            target = native_costs.path(api)
            if target.exists() and read(target) != model:
                raise ValueError('Refuse to overwrite another model; preserve it before changing activation')
            atomic_json(target, model)
            api.cost_model = native_costs.load(api)
        print(json.dumps({'report': str(args.output_dir / 'report.json'),
                          'activation_eligible': report['activation_eligible'],
                          'test': report['splits']['test']}), flush=True)
        if args.serve:
            with ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(api)) as server:
                print(f'Evidence Query Lab: http://127.0.0.1:{args.port}/', flush=True)
                server.serve_forever()
    finally:
        api.close()


if __name__ == '__main__':
    main()
