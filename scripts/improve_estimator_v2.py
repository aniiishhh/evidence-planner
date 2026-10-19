"""Offline, source-grouped route-choice refresh on the current captured QA operations.

No inference, answer labels, route quotas, or changes to stored scientific data.
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import httpx
import numpy as np
from refresh_estimator import semantic_signature, typed

from evidence_planner.revamp import cost_regression, native_costs
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

OUT = Path('artifacts/revamp/estimator-choice-v2')
PAIRED = Path('artifacts/revamp/accuracy-routing-v2/paired')
DESCRIPTOR = 'data/revamp/corpus-v1/searchable.json'
CONTEXT = ('selection_count', 'source_count', 'selected_rows', 'requested_hits',
           'eligible_vectors', 'eligible_fraction', 'region_filters', 'paper_filters',
           'text_column', 'row_predicates', 'op_lookup', 'op_extrema', 'op_aggregate',
           'op_distinct', 'op_paired', 'op_compare', 'op_hybrid', 'operator_idle_seconds',
           'source_mib', 'join_regions', 'join_rows')


def partition(group):
    n = int(digest(group)[:8], 16) % 10
    return 'train' if n < 6 else 'tune' if n < 8 else 'test'


def scope_group(api, raw, fallback):
    q = typed(raw)
    papers = (sorted({api.native.columns[api.native.aliases[s.column]]['paper_id'] for s in q.selections})
              if raw['type'] == 'Step' else sorted(q.paper_ids))
    return 'sources:' + ','.join(papers) if papers else 'broad:' + fallback


def freeze(api):
    path = OUT/'workload.json'
    if path.exists():
        return read(path)
    assert (OUT/'baseline-model.json').exists(), 'Preserve the deployed model before changing its identity'
    questions = read(PAIRED.parent/'workload.json')['questions']
    kinds = {q['id']: q['kind'] for q in questions}
    cases = []
    for path in sorted((PAIRED/'engine').glob('*.json')):
        saved = read(path)
        operations = saved['operations']
        if not operations:
            continue
        group = scope_group(api, operations[-1], saved['id'])
        vector_path = str(PAIRED/'vectors/engine'/path.with_suffix('.npz').name)
        for i, op in enumerate(operations):
            cases.append({'id': saved['id']+f':op{i}', 'question_id': saved['id'], 'category': kinds[saved['id']],
                'track': 'qa', 'type': op['type'], 'query': op['query'], 'vector_key': op['vector_key'],
                'vector_path': vector_path, 'group': group, 'original_selected': op['selected']})
    # Physical coverage probes are independent of QA grades and timing outcomes.
    # Use saved document vectors; these are explicitly not extra NL QA questions.
    historical = read('artifacts/revamp/estimator-refresh-v1/workload.json')['cases']
    for kind, count in [('hybrid', 24), ('semantic', 12)]:
        candidates = [c for c in historical if c['track']=='curated_candidates' and c['type']=='RetrievalQuery'
                      and c['query']['kind']==kind and (kind=='hybrid' or not c['query']['paper_ids'])]
        for old in sorted(candidates, key=lambda c: digest(c['id']))[:count]:
            cases.append({'id': 'coverage:'+old['id'], 'question_id': old['id'], 'category': 'physical_coverage',
                'track': 'coverage', 'type': old['type'], 'query': old['query'], 'vector_key': old['vector_key'],
                'vector_path': 'artifacts/revamp/estimator-refresh-v1/vectors.npz',
                'group': scope_group(api, old, 'coverage:'+kind), 'original_selected': None})
    # Join source groups when an identical physical program occurs in both.
    # Every repetition, alternative, and state of that program stays in one split.
    parent = {c['group']: c['group'] for c in cases}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    seen = {}
    for c in cases:
        fingerprint = digest([c['type'], c['query'], c['vector_key']])
        if fingerprint in seen:
            a, b = find(c['group']), find(seen[fingerprint])
            parent[max(a,b)] = min(a,b)
        seen[fingerprint] = c['group']
    buckets = defaultdict(list)
    for c in cases:
        c['group'] = find(c['group'])
        c['split'] = partition(c['group'])
        family = 'numerical' if c['type']=='Step' else c['query']['kind']
        buckets[(c['split'],family)].append(c)
    idle = set()
    for group in buckets.values():
        idle.update(c['id'] for c in sorted(group,key=lambda c:digest(c['id']))[:7])
    for c in cases:
        c['idle_probe'] = c['id'] in idle
    result = {'identity': native_costs.identity(api), 'features': list(native_costs.FEATURES),
        'baseline_sha256': sha(OUT/'baseline-model.json'), 'qa_manifest_sha256': sha(PAIRED/'manifest.json'),
        'script_sha256': sha(__file__), 'cases': cases,
        'policy': 'All 671 captured DB dispatches from the 295-question evaluation, including auxiliary work; '
                  'plus separately labeled physical coverage probes. Source-scope groups use a fixed 60/20/20 hash split; '
                  'broad requests are grouped by original question, not held-out papers. Identical programs never cross splits. '
                  'Two randomized warm measurements per route; seven stable-hash cases per split/family also get '
                  'one second idle before each route (outside timers). No QA grades, forced routes, or timing retries.'}
    atomic_json(OUT/'workload.json',result)
    print(json.dumps({'frozen':len(cases), 'idle_probes':len(idle),
        'splits':dict(Counter(c['split'] for c in cases))}),flush=True)
    return result


def old_prediction(model, features, route):
    values = dict(zip(native_costs.FEATURES,features,strict=True))
    value = cost_regression.predict(model,[values[f] for f in model['features']])
    calibration = model.get('idle_calibration')
    if calibration:
        gap = values['operator_idle_seconds']
        fraction = min(1,max(0,(gap-calibration['active_seconds']) /
                                (calibration['idle_seconds']-calibration['active_seconds'])))
        value *= 1+fraction*(calibration['route_factors'].get(route,1)-1)
    return value


def measure(api, frozen):
    if frozen['identity'] != native_costs.identity(api) or frozen['script_sha256'] != sha(__file__):
        raise ValueError('Frozen measurement runtime changed')
    api.cost_model = None
    (OUT/'samples').mkdir(parents=True,exist_ok=True)
    vectors = {}
    rows = []
    with patch.object(httpx.Client,'send',side_effect=RuntimeError('Offline estimator replay')):
        for i, case in enumerate(frozen['cases']):
            target = OUT/'samples'/(digest(case['id'])[:24]+'.json')
            if target.exists():
                rows.extend(read(target))
                continue
            q = typed(case)
            vec = None
            if case['vector_key']:
                key = (case['vector_path'],case['vector_key'])
                if key not in vectors:
                    with np.load(case['vector_path'],allow_pickle=False) as data:
                        vectors[key] = data[case['vector_key']].copy()
                vec = vectors[key]
            states = [('warm',2)] + ([('idle',1)] if case['idle_probe'] else [])
            collected = []
            reference = None
            for state,reps in states:
                routes = [p['id'] for p in api.plans(q) if p['eligible']]
                samples,features = defaultdict(list),defaultdict(list)
                planning = []
                error = None
                try:
                    for rep in range(reps):
                        order = np.random.default_rng(int(digest([case['id'],state,rep])[:8],16)).permutation(routes)
                        for route in order:
                            if state=='idle':
                                time.sleep(1)
                            begin = perf_counter()
                            plans = api.plans(q)
                            planning.append((perf_counter()-begin)*1000)
                            plan = next(p for p in plans if p['id']==route)
                            result = api.execute(q,route,vec)
                            signature = semantic_signature(result['signature'])
                            if reference is not None and reference != signature:
                                raise RuntimeError('Equivalent physical results disagree')
                            reference = signature
                            samples[route].append(result['observed_ms'])
                            features[route].append([plan['estimated_work'][f] for f in native_costs.FEATURES])
                except ValueError as exc:
                    error = str(exc)
                collected.append(case | {'state':state, 'error':error, 'signature':reference,
                    'feature_planning_ms':median(planning) if planning else None,
                    'plans':[{'id':r,'features':np.median(features[r],axis=0).tolist(),
                        'median_ms':median(samples[r]),'samples_ms':samples[r]} for r in routes if len(samples[r])==reps]})
            atomic_json(target,collected)
            rows.extend(collected)
            if i%20==0 or i+1==len(frozen['cases']):
                print(json.dumps({'measured':i+1,'total':len(frozen['cases']),'error':error}),flush=True)
    atomic_json(OUT/'samples.json',{'identity':frozen['identity'],'rows':rows})
    return rows


def export_forest(forest):
    def thresholds(values):
        rounded = np.asarray(values,dtype=np.float32)
        high = rounded.astype(np.float64)>values
        rounded[high] = np.nextafter(rounded[high],np.float32(-np.inf))
        return rounded.astype(np.float64).tolist()
    return {'model_family':'extra_trees_log','trees':[
        {'left':e.tree_.children_left.tolist(),'right':e.tree_.children_right.tolist(),
         'feature':e.tree_.feature.tolist(),'threshold':thresholds(e.tree_.threshold),
         'value':e.tree_.value[:,0,0].tolist()} for e in forest.estimators_]}


def fit_forest(x,y, *, min_samples_leaf=2):
    from sklearn.ensemble import ExtraTreesRegressor
    forest = ExtraTreesRegressor(n_estimators=96,max_depth=18,min_samples_leaf=min_samples_leaf,
                                 max_features=1.0,random_state=510,n_jobs=1)
    forest.fit(np.asarray(x,dtype=np.float32),y)
    exported = export_forest(forest)
    if not np.allclose(np.log([cost_regression.predict(exported,p) for p in x]),forest.predict(x),atol=1e-10):
        raise ValueError('Portable model differs from training library')
    return exported


def choose_model(rows):
    training = [r for r in rows if r['split']=='train' and not r['error'] and r['plans']]
    prior = read(OUT/'baseline-model.json')
    indices = [native_costs.FEATURES.index(f) for f in CONTEXT]
    x,y = [],[]
    for row in training:
        winner = min(row['plans'],key=lambda p:(old_prediction(prior,p['features'],p['id']),p['id']))
        x.append([winner['features'][i] for i in indices])
        y.append(np.log(winner['median_ms']/old_prediction(prior,winner['features'],winner['id'])))
    context_model = fit_forest(x,y,min_samples_leaf=8)
    candidates = [{'model_family':'context_calibrated_prior_log','features':list(native_costs.FEATURES),
                   'prior':prior,'context_indices':indices,'context_model':context_model,'shrinkage':amount}
                  for amount in (.25,.5,1.0)]
    baseline_checks = assess([r for r in rows if r['split']=='tune'],prior,True)
    baseline_score = summary(baseline_checks)
    scores = []
    for model in candidates:
        checks = assess([r for r in rows if r['split']=='tune'],model)
        # Equal total weight per source group; repeated/correlated questions do
        # not get extra influence merely by producing more DB operations.
        grouped = defaultdict(list)
        for c in checks:
            grouped[c['group']].append(3*np.log(c['regret']) + .25*np.log(c['q_error']))
        loss = float(np.mean([np.mean(v) for v in grouped.values()]))
        score = summary(checks)
        admissible = (score['within_20_percent'] >= baseline_score['within_20_percent'] and
                      score['selected_ms'] <= baseline_score['selected_ms'])
        scores.append({'family':model['model_family'],'shrinkage':model['shrinkage'],
                       'loss':loss,'admissible':admissible,**score})
    eligible = [i for i,s in enumerate(scores) if s['admissible']]
    if not eligible:
        raise ValueError('No correction improves tuning route choices; keep deployed prior')
    best = min(eligible,key=lambda i:scores[i]['loss'])
    return candidates[best],scores


def assess(rows,model,old=False):
    checks = []
    for row in rows:
        if row['error'] or not row['plans']:
            continue
        observed = row['plans']
        predictions = {p['id']:(old_prediction(model,p['features'],p['id']) if old else
                               cost_regression.predict(model,p['features'])) for p in observed}
        chosen = min(observed,key=lambda p:(predictions[p['id']],p['id']))
        fastest = min(observed,key=lambda p:(p['median_ms'],p['id']))
        predicted,actual = predictions[chosen['id']],chosen['median_ms']
        checks.append({k:row[k] for k in ('id','question_id','category','track','split','state','group')} |
            {'selected':chosen['id'],'fastest':fastest['id'],'predicted_ms':predicted,'observed_ms':actual,
             'fastest_ms':fastest['median_ms'],'regret':actual/fastest['median_ms'],
             'q_error':max(predicted/actual,actual/predicted),'absolute_error_ms':abs(predicted-actual),
             'planning_ms':row['feature_planning_ms']})
    return checks


def summary(checks):
    if not checks:
        return {'operations':0}
    return {'operations':len(checks),'questions':len({c['question_id'] for c in checks}),
        'exact_fastest':sum(c['selected']==c['fastest'] for c in checks),
        'within_20_percent':sum(c['regret']<=1.2 for c in checks),
        'within_factor_2':sum(c['q_error']<=2 for c in checks),
        'median_prediction_factor':median(c['q_error'] for c in checks),
        'median_absolute_error_ms':median(c['absolute_error_ms'] for c in checks),
        'p95_regret':float(np.percentile([c['regret'] for c in checks],95)),
        'selected_ms':sum(c['observed_ms'] for c in checks),'oracle_ms':sum(c['fastest_ms'] for c in checks),
        'route_counts':dict(Counter(c['selected'] for c in checks)),
        'fastest_route_counts':dict(Counter(c['fastest'] for c in checks))}


def consistent_context(rows):
    from copy import deepcopy

    rows = deepcopy(rows)
    index = native_costs.FEATURES.index('operator_idle_seconds')
    for row in rows:
        if not row['plans']:
            continue
        gap = median(p['features'][index] for p in row['plans'])
        for plan in row['plans']:
            plan['features'][index] = gap
    return rows


def train_and_report(api,rows):
    rows = consistent_context(rows)
    model,scores = choose_model(rows)
    model.update(features=list(native_costs.FEATURES),identity=native_costs.identity(api),
        generation_id=api.descriptor['generation_id'],status='measured_estimator_choice_v2',
        target='operator_plus_materialization_plus_result_assembly_ms',
        samples_sha256=sha(OUT/'samples.json'),workload_sha256=sha(OUT/'workload.json'),
        training_script_sha256=sha(__file__))
    atomic_json(OUT/'model.json',model)
    old = read(OUT/'baseline-model.json')
    before,after = assess(rows,old,True),assess(rows,model)
    report = {'policy':read(OUT/'workload.json')['policy'], 'identity':model['identity'],
        'family':model['model_family'],'selection_rule':'Source-group mean(3*log route regret + .25*log prediction factor), tuning only; '
            'corrections must not worsen tuning near-fastest choices or summed execution time',
        'development_note':'Initial absolute/relative candidates failed the activation gate and were preserved. '
            'Route-changing corrections also failed to generalize. Final context calibration preserves prior ordering; '
            'all candidates use one shared activity snapshot as production does. The same held-out fold is reused for '
            'development assessment; a separate forward audit supplies fresh timing validation.',
        'candidates':scores,'splits':{split:{'operations':sum(r['split']==split for r in rows),
            'groups':len({r['group'] for r in rows if r['split']==split}),
            'route_observations':sum(len(r['plans']) for r in rows if r['split']==split and not r['error'])}
            for split in ('train','tune','test')},
        'errors':[{'id':r['id'],'state':r['state'],'error':r['error']} for r in rows if r['error']],
        'equivalent_operations':sum(not r['error'] and bool(r['plans']) for r in rows), 'results':{}}
    for label,predicate in {
        'qa_all_warm':lambda c:c['track']=='qa' and c['state']=='warm',
        'qa_heldout_warm':lambda c:c['track']=='qa' and c['split']=='test' and c['state']=='warm',
        'heldout_all_states':lambda c:c['split']=='test',
        'heldout_idle':lambda c:c['split']=='test' and c['state']=='idle',
        'coverage_warm':lambda c:c['track']=='coverage' and c['state']=='warm',
    }.items():
        report['results'][label] = {'before':summary([c for c in before if predicate(c)]),
                                   'after':summary([c for c in after if predicate(c)])}
    report['by_category'] = {kind:{'before':summary([c for c in before if c['category']==kind and c['state']=='warm']),
                                 'after':summary([c for c in after if c['category']==kind and c['state']=='warm'])}
                             for kind in sorted({c['category'] for c in after if c['track']=='qa'})}
    atomic_json(OUT/'checks.json',{'before':before,'after':after})
    atomic_json(OUT/'report.json',report)
    atomic_json('docs/results/estimator-choice-v2.json',report)
    print(json.dumps({'family':report['family'],'splits':report['splits'],'results':report['results']},indent=2),flush=True)
    return model,report


def activate(api,model,report,rows):
    held = report['results']['heldout_all_states']
    before,after = held['before'],held['after']
    if (after['exact_fastest'] < before['exact_fastest'] or
        after['within_20_percent'] < before['within_20_percent'] or
        after['selected_ms'] > before['selected_ms'] or
        after['median_prediction_factor'] >= before['median_prediction_factor']):
        raise ValueError('Held-out activation gate failed; preserve model without deploying')
    if native_costs.identity(api) != model['identity']:
        raise ValueError('Activation runtime changed')
    api.cost_model = model
    checks = []
    for row in consistent_context(rows):
        if row['split']!='test' or row['state']!='warm' or row['error']:
            continue
        start = perf_counter()
        plans = [p for p in api.plans(typed(row)) if p['eligible']]
        checks.append({'id':row['id'],'planning_ms':(perf_counter()-start)*1000,
                       'selected':min(plans,key=lambda p:(p['estimated_ms'],p['id']))['id']})
        for p in plans:
            expected = cost_regression.predict(model,[p['estimated_work'][f] for f in native_costs.FEATURES])
            if not np.isclose(p['estimated_ms'],expected):
                raise ValueError('Runtime prediction differs from exported model')
    target = native_costs.path(api)
    if target.exists() and read(target) != model:
        raise ValueError('Refuse to overwrite an existing model')
    atomic_json(target,model)
    if native_costs.load(api)!=model:
        raise ValueError('Activated model failed compatibility load')
    atomic_json(OUT/'activation.json',{'model_path':str(target),'identity':model['identity'],
        'heldout_checks':len(checks),'median_planning_ms':median(c['planning_ms'] for c in checks),
        'p95_planning_ms':float(np.percentile([c['planning_ms'] for c in checks],95))})
    print(json.dumps({'activated':str(target),'checked':len(checks)}),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['measure','train','activate','all'])
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    api = EvidenceAPI(Path.cwd(),descriptor_path=DESCRIPTOR,verify=False)
    try:
        if args.phase in {'measure','all'}:
            measure(api,freeze(api))
        if args.phase in {'train','all'}:
            train_and_report(api,read(OUT/'samples.json')['rows'])
        if args.phase in {'activate','all'}:
            activate(api,read(OUT/'model.json'),read(OUT/'report.json'),read(OUT/'samples.json')['rows'])
    finally:
        api.close()


if __name__=='__main__':
    main()
