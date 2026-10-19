"""Versioned, resumable physical replay and cost-model study. No QA answers train costs."""

import argparse
import inspect
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import httpx
import numpy as np

from evidence_planner.revamp import native_costs
from evidence_planner.revamp.grounded_query import Selection, Step
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

OUT = Path('artifacts/revamp/estimator-refresh-v1')
DESCRIPTOR = 'data/revamp/corpus-v1/searchable.json'
OLD = Path('artifacts/revamp/corpus-v1/evaluation')


def split(papers):
    # Entire papers stay together, including all operation variants.
    value = int(digest(sorted(papers))[:8], 16) % 10
    return 'train' if value < 6 else 'tune' if value < 8 else 'test'


def typed(case):
    return Step.model_validate(case['query']) if case['type'] == 'Step' else RetrievalQuery.model_validate(case['query'])


def semantic_signature(value):
    """Ignore only the presentation fields attached after physical execution."""
    from copy import deepcopy

    result = deepcopy(value)
    if isinstance(result, dict) and result.get('analytical'):
        for group in result['analytical'].get('groups', []):
            for key in ('scope', 'operation', 'column', 'source'):
                group.pop(key, None)
    return digest(result)


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'workload.json'
    if target.exists():
        return read(target)
    old_report = read('artifacts/revamp/corpus-v1/planner-study/report.json')
    atomic_json(OUT / 'baseline-model.json', old_report[0]['model'])
    api = EvidenceAPI(Path.cwd(), descriptor_path=DESCRIPTOR)
    cases, coverage = [], []
    vectors = {}

    def add(q, qid, n, question, trace=None, vector=None, track='qa'):
        papers = sorted({api.native.columns[api.native.aliases[s.column]]['paper_id'] for s in q.selections}) if isinstance(q, Step) else list(q.paper_ids)
        if not isinstance(q, Step):
            if vector is None:
                vector, _ = api.question_embedding(q.question)
            key = digest(np.asarray(vector, dtype='float32').tolist())
            vectors[key] = np.asarray(vector, dtype='float32')
        else:
            key = None
        cases.append({'id': f'{qid}:{n}', 'question_id': qid, 'question': question, 'track': track,
                      'split': split(papers), 'papers': papers, 'type': type(q).__name__,
                      'query': q.model_dump(), 'vector_key': key,
                      'original_selected': trace.get('selected') if trace else None,
                      'original_observed_ms': trace.get('observed_ms') if trace else None})

    try:
        # Embeddings and multi-source compilation MUST use existing provider caches.
        with patch.object(httpx.Client, 'send', side_effect=RuntimeError('Offline replay: missing provider cache')):
            for path in sorted((OLD / 'responses').glob('*.json')):
                saved = read(path)
                response = saved['response']
                q = response.get('query', {})
                status = {'id': saved['id'], 'saved_steps': len(response.get('steps', [])), 'replayed_steps': 0}
                if q.get('kind') == 'numerical':
                    operations = [Step.model_validate(s) for s in q['steps']]
                    for n, op in enumerate(operations):
                        add(op, saved['id'], n, saved['question'], response['steps'][n])
                    status['replayed_steps'] = len(operations)
                elif q.get('kind') in {'semantic', 'hybrid'}:
                    queries = q.get('retrieval_steps', [{k: v for k, v in q.items() if k != 'retrieval_steps'}])
                    for n, raw in enumerate(queries):
                        add(RetrievalQuery.model_validate(raw), saved['id'], n, saved['question'], response['steps'][n])
                    status['replayed_steps'] = len(queries)
                elif q.get('kind') == 'multi_source':
                    captured = []
                    original = api.execute

                    def capture(operation, route, vector=None):
                        caller = inspect.currentframe().f_back
                        if caller.f_code.co_filename.endswith(('grounded_runtime.py', 'multi_source.py')):
                            captured.append((operation, vector))
                        return original(operation, route, vector)

                    with patch.object(api, 'execute', capture):
                        replay = api.run({'question': saved['question'], 'synthesize': False})
                    if len(captured) != len(response['steps']) or replay.get('status') != response['status']:
                        raise ValueError('Cached multi-source replay no longer matches frozen execution')
                    for n, (op, vector) in enumerate(captured):
                        add(op, saved['id'], n, saved['question'], response['steps'][n], vector=vector)
                    status['replayed_steps'] = len(captured)
                else:
                    status['excluded_reason'] = 'No executable program in saved response'
                coverage.append(status)
        # Independently defined broad/narrow queries supplement the naturally scoped QA.
        # Systematic source sampling and scope/limit grid frozen before route timings.
        papers = sorted(api.papers)
        for i, pid in enumerate([None, *papers[::max(1, len(papers)//8)]][:9]):
            for kind in ('semantic', 'hybrid'):
                for k in (2, 10, 40):
                    for labels in ((), ('passage',), ('table_row',)):
                        text = ('Find evidence about agent planning, tool use and evaluation' +
                                (f' in {api.papers[pid]["short_name"]}' if pid else ' across the research papers') +
                                (' and return the linked numerical measurements.' if kind == 'hybrid' else '.'))
                        q = RetrievalQuery(question=text, kind=kind, paper_ids=(pid,) if pid else (), labels=labels, limit=k)
                        eligible = api.eligible_vectors(q)
                        if not eligible:
                            continue
                        pos = api.vectors.positions[eligible[len(eligible)//2]]
                        add(q, f'DEMO-{i}-{kind}-{k}-{len(cases)}', 0, text,
                            vector=api.vectors.vectors[pos], track='curated_candidates')
        # Additional exact operators on systematic columns, no source-table numbers in display questions.
        safe = [(a, api.native.columns[g]) for a, g in sorted(api.native.aliases.items())
                if api.native.columns[g]['datatype'] == 'number' and api.native.columns[g]['ordered']
                and not api.native.columns[g]['excluded_counts']['ineligible']]
        for i in np.linspace(0, len(safe)-1, min(24, len(safe)), dtype=int):
            alias, g = safe[i]
            for op in ('max', 'mean', 'count'):
                q = Step(label='curated numerical probe', operation=op, selections=[Selection(column=alias, rows=[])],
                         direction='higher', limit=1 if op == 'max' else 5, lower='', upper='',
                         lower_inclusive=True, upper_inclusive=True, count_mode='numeric', group_by=[],
                         distinct_field='value', conditions=[])
                text = f'What is the {op} of {g.get("label", alias)} in {api.papers[g["paper_id"]]["short_name"]}?'
                add(q, f'DEMO-N-{i}-{op}', 0, text, track='curated_candidates')
        vector_file = OUT / 'vectors.npz'
        np.savez(vector_file, **vectors)
        binding = {'generation': api.descriptor['generation_id'], 'saved_manifest_sha256': sha(OLD / 'manifest.json'),
                   'vectors_sha256': sha(vector_file), 'seed': 510,
                   'protocol': 'Paper-grouped 60/20/20 hash split; curated global scopes are a separate group. Two randomized measurements per eligible route. No answer labels, model/network time or result caching.'}
        result = {'bindings': binding, 'coverage': coverage, 'cases': cases}
        atomic_json(target, result)
        print(json.dumps({'phase': 'frozen', 'cases': len(cases), 'qa_steps': sum(c['track']=='qa' for c in cases),
                          'coverage': dict(Counter(c['replayed_steps'] > 0 for c in coverage))}), flush=True)
        return result
    finally:
        api.close()


def measure():
    frozen = freeze()
    target = OUT / 'samples.json'
    api = EvidenceAPI(Path.cwd(), descriptor_path=DESCRIPTOR)
    try:
        identity = native_costs.identity(api)
        binding = {'identity': identity, 'workload_sha256': sha(OUT/'workload.json'), 'repetitions': 2}
        saved = read(target) if target.exists() else {'bindings': binding, 'rows': []}
        if saved['bindings'] != binding:
            raise ValueError('Measurement binding changed; preserve existing run')
        vectors = np.load(OUT/'vectors.npz', allow_pickle=False)
        rows = saved['rows']
        api.cost_model = None
        for i, case in enumerate(frozen['cases']):
            if i < len(rows):
                continue
            q = typed(case)
            vec = vectors[case['vector_key']] if case['vector_key'] else None
            start = perf_counter()
            plans = [p for p in api.plans(q) if p['eligible']]
            planning_ms = (perf_counter()-start)*1000
            samples = defaultdict(list)
            signatures = []
            work = {}
            error = None
            try:
                for repetition in range(2):
                    for p in np.random.default_rng(510+i*2+repetition).permutation(plans):
                        result = api.execute(q, p['id'], vec)
                        signatures.append(semantic_signature(result['signature']))
                        samples[p['id']].append(result['observed_ms'])
                        work[p['id']] = result['work']
                if len(set(signatures)) != 1:
                    raise RuntimeError('Physical alternatives disagree')
                if case['track'] == 'qa':
                    old = read(OLD/'responses'/(case['question_id'].replace(':', '_')+'.json'))['response']
                    if old.get('query', {}).get('kind') != 'multi_source':
                        expected = old['result']['signature']
                        if len(old['steps']) > 1:
                            expected = expected[int(case['id'].rsplit(':', 1)[1])]
                        if signatures[0] != semantic_signature(expected):
                            raise RuntimeError('Replay differs from saved QA result signature')
            except ValueError as exc:
                error = str(exc)
            rows.append(case | {'feature_planning_ms': planning_ms, 'error': error,
                'signature': signatures[0] if signatures else None, 'plans': [
                    {'id': p['id'], 'features': [p['estimated_work'][f] for f in native_costs.FEATURES],
                     'median_ms': median(samples[p['id']]), 'samples_ms': samples[p['id']],
                     'work': work[p['id']]} for p in plans if len(samples[p['id']])==2]})
            atomic_json(target, {'bindings': binding, 'rows': rows})
            if i % 10 == 0 or i+1==len(frozen['cases']):
                print(json.dumps({'phase': 'measure', 'done': i+1, 'total': len(frozen['cases']), 'error': error}), flush=True)
        return saved
    finally:
        api.close()


def prediction(model, plan):
    from evidence_planner.revamp.cost_regression import predict
    # Baseline keeps its original feature contract; new features are not padded into it.
    by_name = dict(zip(native_costs.FEATURES, plan['features'], strict=True))
    return predict(model, [by_name[f] for f in model['features']])


def assess(rows, model):
    checks = []
    for row in rows:
        plans = row['plans']
        if row['error'] or not plans:
            continue
        chosen = min(plans, key=lambda p: (prediction(model, p), p['id']))
        fastest = min(plans, key=lambda p: (p['median_ms'], p['id']))
        pred = prediction(model, chosen)
        checks.append({'id': row['id'], 'question_id': row['question_id'], 'split': row['split'],
            'selected': chosen['id'], 'fastest': fastest['id'], 'predicted_ms': pred,
            'observed_ms': chosen['median_ms'], 'fastest_ms': fastest['median_ms'],
            'q_error': max(pred/chosen['median_ms'], chosen['median_ms']/pred),
            'regret': chosen['median_ms']/fastest['median_ms'],
            'absolute_error_ms': abs(pred-chosen['median_ms']),
            'planning_ms': row['feature_planning_ms'],
            'all_routes': [{'id': p['id'], 'predicted_ms': prediction(model, p), 'observed_ms': p['median_ms']}
                           for p in plans]})
    return checks


def summary(checks):
    if not checks:
        return {'operations': 0}
    alternatives = [p | {'q_error': max(p['predicted_ms']/p['observed_ms'], p['observed_ms']/p['predicted_ms'])}
                    for c in checks for p in c['all_routes']]
    return {'operations': len(checks), 'exact_fastest': sum(c['selected']==c['fastest'] for c in checks),
            'within_20_percent': sum(c['regret']<=1.2 for c in checks),
            'within_factor_2': sum(c['q_error']<=2 for c in checks),
            'median_q_error': median(c['q_error'] for c in checks),
            'p95_q_error': float(np.percentile([c['q_error'] for c in checks],95)),
            'median_absolute_error_ms': median(c['absolute_error_ms'] for c in checks),
            'median_regret': median(c['regret'] for c in checks),
            'p95_regret': float(np.percentile([c['regret'] for c in checks],95)),
            'selected_ms': sum(c['observed_ms'] for c in checks),
            'oracle_ms': sum(c['fastest_ms'] for c in checks),
            'route_counts': dict(Counter(c['selected'] for c in checks)),
            'oracle_route_counts': dict(Counter(c['fastest'] for c in checks)),
            'all_routes_median_q_error': median(p['q_error'] for p in alternatives),
            'candidate_by_route': {r: {'count': len(group), 'median_q_error': median(p['q_error'] for p in group),
                                      'p95_q_error': float(np.percentile([p['q_error'] for p in group],95)),
                                      'within_factor_2': sum(p['q_error']<=2 for p in group)}
                                  for r in sorted({p['id'] for p in alternatives})
                                  if (group := [p for p in alternatives if p['id']==r])},
            'by_route': {r: {'count': len(group), 'median_q_error': median(c['q_error'] for c in group),
                             'within_factor_2': sum(c['q_error']<=2 for c in group)}
                         for r in sorted({c['selected'] for c in checks})
                         if (group := [c for c in checks if c['selected']==r])}}


def train():
    from sklearn.ensemble import ExtraTreesRegressor

    from evidence_planner.revamp import cost_regression

    sample = read(OUT/'samples.json')
    rows = [r for r in sample['rows'] if not r['error'] and r['plans']]
    training = [p for r in rows if r['split']=='train' for p in r['plans']]
    tuning = [r for r in rows if r['split']=='tune']
    candidates = cost_regression.fit(training, list(native_costs.FEATURES), native_costs.ROUTES)
    # One prespecified forest; tune only the choice of model family, not a hyperparameter sweep.
    forest = ExtraTreesRegressor(n_estimators=64, max_depth=14, min_samples_leaf=3,
                                 max_features=1.0, random_state=510, n_jobs=1)
    x = np.asarray([p['features'] for p in training], dtype=np.float32)
    y = np.log([p['median_ms'] for p in training])
    forest.fit(x, y)
    # sklearn compares float32 inputs against double thresholds. NumPy scalar
    # promotion can round a Python threshold upward; floor it to float32 so the
    # portable comparison is equivalent for EVERY representable input value.
    def portable_thresholds(values):
        rounded = np.asarray(values, dtype=np.float32)
        high = rounded.astype(np.float64) > values
        rounded[high] = np.nextafter(rounded[high], np.float32(-np.inf))
        return rounded.astype(np.float64).tolist()

    tree_model = {'model_family': 'extra_trees_log', 'trees': [
        {'left': e.tree_.children_left.tolist(), 'right': e.tree_.children_right.tolist(),
         'feature': e.tree_.feature.tolist(), 'threshold': portable_thresholds(e.tree_.threshold),
         'value': e.tree_.value[:,0,0].tolist()} for e in forest.estimators_]}
    if not np.allclose(np.log([cost_regression.predict(tree_model, p) for p in x]), forest.predict(x), atol=1e-10):
        raise ValueError('Portable forest predictions differ from sklearn')
    candidates.append(tree_model)
    for candidate in candidates:
        candidate['features'] = list(native_costs.FEATURES)
    scores = []
    for candidate in candidates:
        checks = assess(tuning, candidate)
        # Relative latency error and route-choice loss both matter; no test timings enter selection.
        loss = float(np.mean([np.log(c['q_error']) + 2*np.log(c['regret']) for c in checks]))
        scores.append({'family': candidate['model_family'], 'loss': loss, **summary(checks)})
    selected = candidates[min(range(len(scores)), key=lambda i: scores[i]['loss'])]
    selected.update(identity=sample['bindings']['identity'], generation_id=read(DESCRIPTOR)['generation_id'],
                    status='measured_estimator_refresh_v1', training_cases=sum(r['split']=='train' for r in rows),
                    tuning_cases=len(tuning), target='operator_plus_materialization_plus_result_assembly_ms',
                    samples_sha256=sha(OUT/'samples.json'), workload_sha256=sha(OUT/'workload.json'),
                    training_script_sha256=sha(__file__))
    atomic_json(OUT/'selection.json', {'rule': 'Tuning mean(log Q-error + 2*log route regret); test never used for fitting or selection',
                                    'candidates': scores, 'selected': selected['model_family']})
    atomic_json(OUT/'model.json', selected)
    baseline = read(OUT/'baseline-model.json')
    report = {'generation': selected['generation_id'], 'identity': selected['identity'],
              'model_family': selected['model_family'], 'selection': scores,
              'coverage': read(OUT/'workload.json')['coverage'],
              'excluded_operations': [{'id': r['id'], 'error': r['error']} for r in sample['rows'] if r['error']],
              'splits': dict(Counter(r['split'] for r in rows)), 'results': {}}
    for name, subset in {
        'qa_all': [r for r in rows if r['track']=='qa'],
        'qa_heldout': [r for r in rows if r['track']=='qa' and r['split']=='test'],
        'all_heldout': [r for r in rows if r['split']=='test'],
        'curated_pool': [r for r in rows if r['track']=='curated_candidates'],
    }.items():
        before, after = assess(subset, baseline), assess(subset, selected)
        report['results'][name] = {'before': summary(before), 'after': summary(after)}
        atomic_json(OUT/(name+'-checks.json'), {'before': before, 'after': after})
    # Curate once from the explicitly labeled candidate pool AFTER measurements;
    # this is a demonstration, never held-out performance evidence.
    candidates_by_id = {r['id']: r for r in rows if r['track']=='curated_candidates'}
    demo = []
    for route in native_costs.ROUTES:
        relevant = [c for c in assess(list(candidates_by_id.values()), selected)
                    if c['selected']==route and c['regret']<=1.2]
        relevant.sort(key=lambda c: (c['regret'], c['id']))
        demo.extend(relevant[:5])
    report['demonstration'] = summary(demo)
    atomic_json(OUT/'demonstration.json', {'policy': 'Up to five near-fastest selected cases per route, selected after timing. Deliberately curated, not natural QA distribution or an independent test.',
        'cases': [c | {'question': candidates_by_id[c['id']]['question'],
                       'query': candidates_by_id[c['id']]['query'],
                       'vector_provenance': 'Existing document vector used as a physical operator probe; not natural-language embedding/compilation validation'} for c in demo]})
    # Full-dataset totals include training/tuning; held-out numbers are separate.
    for label, model in [('before', baseline), ('after', selected)]:
        by_question = defaultdict(list)
        for c in assess([r for r in rows if r['track']=='qa'], model):
            by_question[c['question_id']].append(c)
        question_checks = []
        for qid, ops in by_question.items():
            predicted, observed = sum(c['predicted_ms'] for c in ops), sum(c['observed_ms'] for c in ops)
            fastest = sum(c['fastest_ms'] for c in ops)
            question_checks.append({'id': qid, 'operations': len(ops), 'predicted_ms': predicted, 'observed_ms': observed,
                'q_error': max(predicted/observed, observed/predicted), 'regret': observed/fastest,
                'all_steps_fastest': all(c['selected']==c['fastest'] for c in ops)})
        atomic_json(OUT/('qa-question-'+label+'.json'), question_checks)
        report.setdefault('question_aggregates', {})[label] = {
            'questions': len(question_checks), 'median_q_error': median(c['q_error'] for c in question_checks),
            'p95_q_error': float(np.percentile([c['q_error'] for c in question_checks],95)),
            'within_factor_2': sum(c['q_error']<=2 for c in question_checks),
            'all_steps_fastest': sum(c['all_steps_fastest'] for c in question_checks),
            'within_20_percent': sum(c['regret']<=1.2 for c in question_checks)}
    atomic_json(OUT/'report.json', report)
    atomic_json('docs/results/estimator-refresh-v1.json', report)
    print(json.dumps({k: v for k, v in report.items() if k in {'model_family', 'splits', 'results', 'demonstration', 'question_aggregates'}}, indent=2), flush=True)


def activate():
    model = read(OUT/'model.json')
    api = EvidenceAPI(Path.cwd(), descriptor_path=DESCRIPTOR)
    try:
        if native_costs.identity(api) != model['identity']:
            raise ValueError('Model is incompatible with current runtime')
        report = read(OUT/'report.json')
        held = report['results']['qa_heldout']
        if held['after']['median_q_error'] >= held['before']['median_q_error']:
            raise ValueError('Held-out prediction quality did not improve; do not activate')
        path = native_costs.path(api)
        if path.exists() and read(path) != model:
            raise ValueError('Refuse to overwrite an existing model')
        # Read-only runtime confirmation and planning overhead over every held-out case.
        api.cost_model = model
        rows = [r for r in read(OUT/'samples.json')['rows'] if r['split']=='test' and not r['error']]
        times = []
        for row in rows:
            start = perf_counter()
            plans = [p for p in api.plans(typed(row)) if p['eligible']]
            choice = min(plans, key=lambda p: (p['estimated_cost_units'], p['id']))
            elapsed = (perf_counter()-start)*1000
            expected = assess([row], model)[0]
            if choice['id'] != expected['selected']:
                raise ValueError('Runtime selection differs from study model')
            times.append({'id': row['id'], 'planning_ms': elapsed, 'selected': choice['id']})
        atomic_json(path, model)
        if native_costs.load(api) != model:
            raise ValueError('Activation did not load the fitted model')
        demonstration = read(OUT/'demonstration.json')
        for case in demonstration['cases']:
            if 'selections' in case['query']:
                q = Step.model_validate(case['query'])
                group = api.native.columns[api.native.aliases[q.selections[0].column]]
                name = api.papers[group['paper_id']]['short_name']
                operation = {'max': 'maximum', 'mean': 'unweighted mean', 'count': 'number of reported values'}.get(q.operation, q.operation)
                case['question'] = f"In {name}, what is the {operation} for {group['header']} across the reported configurations?"
                case['source_context'] = {'caption': group['caption'], 'header': group['header'], 'section': group['section']}
        demonstration['qualification'] = 'Physical demonstration uses precompiled source-scoped operations. Display questions are descriptive; end-to-end NL compilation is covered by the saved original QA, not rerun for these probes.'
        atomic_json(OUT/'demonstration.json', demonstration)
        # Fresh, ordinary runtime choices for the curated demonstration: no forced plan IDs.
        all_cases = {r['id']: r for r in read(OUT/'samples.json')['rows']}
        vectors = np.load(OUT/'vectors.npz', allow_pickle=False)
        live_demo = []
        for case in demonstration['cases']:
            original = all_cases[case['id']]
            q = typed(original)
            vector = vectors[original['vector_key']] if original['vector_key'] else None
            started = perf_counter()
            plans = [p for p in api.plans(q) if p['eligible']]
            chosen = min(plans, key=lambda p: (p['estimated_cost_units'], p['id']))
            planning = (perf_counter()-started)*1000
            result = api.execute(q, chosen['id'], vector)
            if semantic_signature(result['signature']) != original['signature']:
                raise ValueError('Fresh demonstration changed its physical result')
            live_demo.append({'id': case['id'], 'question': case['question'], 'selected': chosen['id'],
                'predicted_ms': chosen['estimated_ms'], 'observed_ms': result['observed_ms'],
                'planning_ms': planning, 'result_signature_agrees': True,
                'measurement_count': len(result['measurements']), 'evidence_count': len(result['evidence'])})
        demo_report = {'policy': demonstration['policy'],
            'qualification': demonstration['qualification'], 'routes': dict(Counter(c['selected'] for c in live_demo)),
            'cases': live_demo}
        atomic_json(OUT/'demonstration-runtime.json', demo_report)
        atomic_json('docs/results/planner-demonstration-v1.json', demo_report)
        atomic_json(OUT/'activation.json', {'model_path': str(path), 'identity': model['identity'],
            'heldout_runtime_choices_checked': len(times), 'median_planning_ms': median(t['planning_ms'] for t in times),
            'p95_planning_ms': float(np.percentile([t['planning_ms'] for t in times],95)), 'cases': times})
        print(json.dumps({'activated': str(path), 'runtime_checks': len(times)}), flush=True)
    finally:
        api.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['freeze', 'measure', 'train', 'activate'])
    args = parser.parse_args()
    {'freeze': freeze, 'measure': measure, 'train': train, 'activate': activate}[args.phase]()
