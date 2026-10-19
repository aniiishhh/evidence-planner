"""Bounded part-5 study: frozen probes, calibration/tuning/test split, one fit.

No LLM requests, QA labels, forced route distribution, or repeated score-driven runs.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from evidence_planner.revamp import cost_regression, native_costs
from evidence_planner.revamp.grounded_query import Selection, Step
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.source_adapter import digest
from evidence_planner.text_indexing import atomic_json

ROOT = Path('artifacts/revamp/finish-part5-v1')
DESCRIPTORS = ['data/revamp/composite-units-v2/searchable.json',
               'data/revamp/mock-attributes-5101/1000/searchable.json',
               'data/revamp/mock-attributes-5101/50000/searchable.json']
BUDGETS = {'calibration': {'numerical': 6, 'attribute': 2, 'semantic': 3, 'hybrid': 2},
           'tuning': {'numerical': 1, 'attribute': 1, 'semantic': 1, 'hybrid': 1},
           'test': {'numerical': 3, 'attribute': 1, 'semantic': 2, 'hybrid': 1}}


def family(query):
    if not isinstance(query, Step):
        return query.kind
    return 'attribute' if query.attribute_filters or any(s.attribute_filters for s in query.selections) else 'numerical'


def structural(query):
    return digest(query.model_dump(exclude={'label', 'question', 'conditions'}))


def workload(api):
    pool = [q for _, q, _ in native_costs.workload(api)]
    safe = [(alias, api.native.columns[gid]) for alias, gid in sorted(api.native.aliases.items())
            if api.native.columns[gid]['datatype'] == 'number'
            and api.native.columns[gid]['ordered']
            and api.native.extraction.get(api.native.columns[gid]['region_id'].removeprefix('region:'), {}).get('status')
            not in {'partial', 'quarantined'}]
    for i, pos in enumerate(np.linspace(0, len(safe)-1, min(8, len(safe)), dtype=int)):
        alias, column = safe[pos]
        base = Step(label='structured operation probe', operation='count', selections=[Selection(column=alias, rows=[])],
                    direction='higher', limit=6, lower='', upper='', lower_inclusive=True, upper_inclusive=True,
                    count_mode='all', group_by=[], distinct_field='value', conditions=[])
        pool.append(base)
        pool.append(base.model_copy(update={'operation': 'distinct', 'distinct_field': 'model_size'}))
        if column['unit'] and not column['excluded_counts']['ineligible']:
            pool.append(base.model_copy(update={'operation': 'mean', 'count_mode': 'numeric', 'group_by': ['row_group']}))
        others = [(a, api.native.columns[g]) for a, g in api.native.aliases.items()
                  if g != column['id'] and api.native.columns[g]['datatype'] == 'number'
                  and (api.native.columns[g]['region_id'], api.native.columns[g]['block'], api.native.columns[g]['unit'])
                  == (column['region_id'], column['block'], column['unit'])]
        if others:
            pool.append(base.model_copy(update={'operation': 'compare', 'comparison': 'gt',
                'selections': [Selection(column=alias, rows=[]), Selection(column=others[0][0], rows=[])]}))
    # Text columns exercise source postings without an eligible decimal route.
    text = [(a, api.native.columns[g]) for a, g in api.native.aliases.items()
            if api.native.columns[g]['datatype'] == 'text']
    for alias, _ in text[:3]:
        pool.append(Step(label='text source probe', operation='lookup', selections=[Selection(column=alias, rows=[])],
                    direction='higher', limit=4, lower='', upper='', lower_inclusive=True, upper_inclusive=True,
                    count_mode='all', group_by=[], distinct_field='value', conditions=[]))
    for pid in list(api.papers)[:3]:
        figures = sorted({rid for r in api.vectors.records if r['paper_id'] == pid and r['label'] == 'figure'
                          for rid in r.get('record_refs', []) if rid.startswith('region:')})
        if figures:
            pool.append(RetrievalQuery(question='physical operator probe', kind='semantic', paper_ids=(pid,),
                                      labels=('figure', 'chart_series'), region_ids=(figures[0],), limit=4))
        pool.append(RetrievalQuery(question='physical operator probe', kind='hybrid', paper_ids=(pid,),
                                  labels=('table_row',), limit=3))
    unique = {structural(q): q for q in pool}
    groups = defaultdict(list)
    for key, query in sorted(unique.items()):
        if isinstance(query, RetrievalQuery) and not api.eligible_vectors(query):
            continue
        groups[family(query)].append((key, query))
    output = []
    used = set()
    for split, budgets in BUDGETS.items():
        for name, count in budgets.items():
            candidates = [(key, q) for key, q in groups[name] if key not in used]
            chosen = []
            if split == 'calibration' and name == 'numerical':
                for op in ['max', 'lookup', 'count', 'distinct', 'mean', 'compare']:
                    choices = [(key, q) for key, q in candidates if q.operation == op]
                    if op == 'lookup':
                        text_choices = [(key, q) for key, q in choices
                                        if api.native.columns[api.native.aliases[q.selections[0].column]]['datatype'] == 'text']
                        choices = text_choices or choices
                    if choices:
                        chosen.append(choices[len(choices)//2])
                chosen = chosen[:count]
            if split == 'test' and name == 'numerical':
                for op in ['max', 'distinct', 'compare']:
                    choices = [(key, q) for key, q in candidates if q.operation == op]
                    if choices:
                        chosen.append(choices[len(choices)//2])
                chosen = chosen[:count]
            remaining = [(key, q) for key, q in candidates if key not in {key for key, _ in chosen}]
            if len(chosen) < count and remaining:
                chosen.extend(remaining[i] for i in np.linspace(
                    0, len(remaining)-1, min(count-len(chosen), len(remaining)), dtype=int))
            for key, query in chosen:
                used.add(key)
                vector = None
                if isinstance(query, RetrievalQuery):
                    eligible = api.eligible_vectors(query)
                    vector = api.vectors.positions[eligible[len(eligible)//2]]
                output.append({'id': key, 'split': split, 'family': name,
                               'type': type(query).__name__, 'query': query.model_dump(), 'vector': vector})
    return output


def query(row):
    return Step.model_validate(row['query']) if row['type'] == 'Step' else RetrievalQuery.model_validate(row['query'])


def measure(descriptor):
    api = EvidenceAPI(Path.cwd(), descriptor_path=descriptor)
    try:
        api.cost_model = None
        identity = native_costs.identity(api)
        frozen = workload(api)
        binding = {'identity': identity, 'descriptor': descriptor, 'workload': digest(frozen), 'repetitions': 2}
        target = ROOT / (identity + '-samples.json')
        saved = json.loads(target.read_text()) if target.exists() else {'bindings': binding, 'rows': []}
        if saved['bindings'] != binding:
            raise ValueError('Frozen study binding changed; do not merge measurement cycles')
        atomic_json(ROOT / (identity + '-workload.json'), frozen)
        rows = saved['rows']
        for i, case in enumerate(frozen):
            if i < len(rows):
                continue
            q = query(case)
            vector = api.vectors.vectors[case['vector']] if case['vector'] is not None else None
            start = perf_counter()
            plans = [p for p in api.plans(q) if p['eligible']]
            feature_ms = (perf_counter()-start)*1000
            samples = {p['id']: [] for p in plans}
            signature, work = None, {}
            for _ in range(2):
                for plan in np.random.default_rng(510+i+_).permutation(plans):
                    result = api.execute(q, plan['id'], vector)
                    if signature is not None and result['signature'] != signature:
                        raise ValueError('Equivalent physical routes disagree; stop cost study')
                    signature = result['signature']
                    samples[plan['id']].append({'observed_ms': result['observed_ms'],
                        'operator_ms': result['operator_ms'], 'materialization_ms': result['materialization_ms'],
                        'result_overhead_ms': result.get('result_overhead_ms', 0)})
                    work[plan['id']] = {'work': result['work'], 'vector_work': result['vector_work']}
            row = case | {'feature_planning_ms': feature_ms, 'plans': [
                {'id': p['id'], 'features': [p['estimated_work'][f] for f in native_costs.FEATURES],
                 'analytical_score': native_costs.analytical_score(p['estimated_work']),
                 'median_ms': median(v['observed_ms'] for v in samples[p['id']]),
                 'samples': samples[p['id']], **work[p['id']]} for p in plans]}
            rows.append(row)
            atomic_json(target, {'bindings': binding, 'rows': rows})
            print(json.dumps({'phase': 'measure', 'descriptor': descriptor, 'case': i+1, 'total': len(frozen),
                              'family': case['family'], 'split': case['split']}), flush=True)
        if identity != native_costs.identity(api):
            raise RuntimeError('Implementation changed while measuring; model activation refused')
        return {'descriptor': descriptor, 'identity': identity, 'generation': api.descriptor['generation_id'],
                'startup': api.startup, 'rows': rows}
    finally:
        api.close()


def assess(rows, model):
    output = []
    for row in rows:
        plans = row['plans']
        chosen = min(plans, key=lambda p: (cost_regression.predict(model, p['features']), p['id']))
        fastest = min(plans, key=lambda p: (p['median_ms'], p['id']))
        predicted = cost_regression.predict(model, chosen['features'])
        output.append({'query_id': row['id'], 'family': row['family'], 'selected': chosen['id'],
            'fastest': fastest['id'], 'selected_ms': chosen['median_ms'], 'fastest_ms': fastest['median_ms'],
            'predicted_ms': predicted, 'regret_ratio': chosen['median_ms']/fastest['median_ms'],
            'q_error': max(predicted/chosen['median_ms'], chosen['median_ms']/predicted),
            'absolute_error_ms': abs(predicted-chosen['median_ms']),
            'route_predictions': [{'route': p['id'], 'predicted_ms': cost_regression.predict(model, p['features']),
                                   'observed_ms': p['median_ms'],
                                   'q_error': max(cost_regression.predict(model, p['features'])/p['median_ms'],
                                                  p['median_ms']/cost_regression.predict(model, p['features']))}
                                  for p in plans]})
    return output


def summarize(checks):
    return {'queries': len(checks), 'within_20_percent': sum(c['regret_ratio'] <= 1.2 for c in checks),
            'route_counts': dict(Counter(c['selected'] for c in checks)),
            'fastest_route_counts': dict(Counter(c['fastest'] for c in checks)),
            'median_regret_ratio': median(c['regret_ratio'] for c in checks),
            'p95_regret_ratio': float(np.percentile([c['regret_ratio'] for c in checks], 95)),
            'median_q_error': median(c['q_error'] for c in checks),
            'p95_q_error': float(np.percentile([c['q_error'] for c in checks], 95)),
            'median_absolute_error_ms': median(c['absolute_error_ms'] for c in checks),
            'median_all_routes_q_error': median(p['q_error'] for c in checks for p in c['route_predictions']),
            'selected_execution_ms': sum(c['selected_ms'] for c in checks),
            'fastest_execution_ms': sum(c['fastest_ms'] for c in checks)}


def choose_model(samples):
    training = [p for s in samples for row in s['rows'] if row['split'] == 'calibration' for p in row['plans']]
    tuning = [row for s in samples for row in s['rows'] if row['split'] == 'tuning']
    candidates = cost_regression.fit(training, list(native_costs.FEATURES), native_costs.ROUTES)
    # Pick once using tuning only, before looking at test outcomes.
    candidate_checks = [assess(tuning, model) for model in candidates]
    best = min(range(len(candidates)), key=lambda i: (
        -sum(c['regret_ratio'] <= 1.2 for c in candidate_checks[i]),
        median(c['q_error'] for c in candidate_checks[i]),
        sum(np.log(c['regret_ratio']) for c in candidate_checks[i])))
    chosen = candidates[best]
    selection = {'selection_rule': 'Tuning within-20% count, then median Q-error, then log regret; no test inputs.',
        'chosen': chosen['model_family'], 'candidates': [dict(model_family=m['model_family'], **summarize(c))
                                                     for m, c in zip(candidates, candidate_checks, strict=True)]}
    return chosen, selection


def run(descriptors=DESCRIPTORS):
    ROOT.mkdir(parents=True, exist_ok=True)
    samples = [measure(d) for d in descriptors]
    chosen, selection = choose_model(samples)
    atomic_json(ROOT / 'selection.json', selection)
    tuning = [row for sample in samples for row in sample['rows'] if row['split'] == 'tuning']
    reports = []
    for sample in samples:
        test = [r for r in sample['rows'] if r['split'] == 'test']
        checks = assess(test, chosen)
        model = chosen | {'identity': sample['identity'], 'generation_id': sample['generation'],
            'features': list(native_costs.FEATURES), 'status': 'measured_finish_part5_v1',
            'pooled_calibration_queries': sum(r['split'] == 'calibration' for s in samples for r in s['rows']),
            'tuning_queries': len(tuning), 'test_queries': len(checks), 'validation': checks,
            'training_bindings': [{'identity': s['identity'], 'generation': s['generation']} for s in samples],
            'qualification': 'One warm local cost study; independent query splits, no QA/model/network timing or route quotas. Payload/cardinality estimates remain statistical.'}
        api = EvidenceAPI(Path.cwd(), descriptor_path=sample['descriptor'])
        try:
            if native_costs.identity(api) != sample['identity']:
                raise RuntimeError('Implementation changed before activation')
            api.cost_model = model
            planning = {}
            for row in test:
                q = query(row)
                readings = {}
                policies = ['fitted', 'analytical'] if int(row['id'][0], 16) % 2 else ['analytical', 'fitted']
                for policy in policies:
                    api.cost_model = model if policy == 'fitted' else None
                    start = perf_counter()
                    plans = api.plans(q)
                    selected = min((p for p in plans if p['eligible']), key=lambda p: (p['estimated_cost_units'], p['id']))
                    readings[policy] = {'planning_ms': (perf_counter()-start)*1000, 'selected': selected['id']}
                planning[row['id']] = readings['fitted'] | {
                    'analytical_planning_ms': readings['analytical']['planning_ms'],
                    'analytical_selected': readings['analytical']['selected']}
            api.cost_model = model
            for check in checks:
                check.update(planning[check['query_id']])
            # Always report every eligible fixed route per execution family.
            comparisons = {}
            for name in sorted({r['family'] for r in test}):
                group = [r for r in test if r['family'] == name]
                eligible_fixed = set.intersection(*(set(p['id'] for p in row['plans']) for row in group))
                heuristic = [min(row['plans'], key=lambda p: (p['analytical_score'], p['id'])) for row in group]
                selected_checks = [c for c in checks if c['family'] == name]
                planning_ms = sum(c['planning_ms'] for c in selected_checks)
                comparisons[name] = {'queries': len(group),
                    'fitted_execution_ms': sum(c['selected_ms'] for c in selected_checks),
                    'fitted_planning_ms': planning_ms,
                    'fitted_with_planning_ms': sum(c['selected_ms'] for c in selected_checks)+planning_ms,
                    'analytical_execution_ms': sum(p['median_ms'] for p in heuristic),
                    'analytical_planning_ms': sum(c['analytical_planning_ms'] for c in selected_checks),
                    'analytical_with_planning_ms': sum(p['median_ms'] for p in heuristic)
                        + sum(c['analytical_planning_ms'] for c in selected_checks),
                    'fixed_execution_ms': {route: sum(next(p['median_ms'] for p in r['plans'] if p['id']==route)
                                                     for r in group) for route in sorted(eligible_fixed)},
                    'fixed_with_legal_fallback_ms': {
                        route: sum(next((p for p in row['plans'] if p['id']==route),
                                        next((p for p in row['plans'] if p['id']=='N_POST'), row['plans'][0]))['median_ms']
                                   for row in group)
                        for route in sorted({p['id'] for row in group for p in row['plans']})}}

            report = {'descriptor': sample['descriptor'], 'startup': sample['startup'],
                      'test_summary': summarize(checks), 'test_checks': checks, 'comparisons': comparisons,
                      'model': model}
            target = native_costs.path(api)
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(target, model)
            if native_costs.load(api) is None:
                raise RuntimeError('Published model failed its generation/code binding')
        finally:
            api.close()
        reports.append(report)
        atomic_json(ROOT / 'report.json', reports)
        print(json.dumps({'phase': 'complete', 'descriptor': sample['descriptor'],
                          'model': chosen['model_family'], **report['test_summary']}), flush=True)
    return reports
