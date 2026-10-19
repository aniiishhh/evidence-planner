"""Bounded per-paper execution and conservative cross-source numerical reduction."""

import json
import re
from decimal import Decimal
from fractions import Fraction
from time import perf_counter

import httpx

from evidence_planner.revamp.analytical import quantity
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.native_catalog import effective_unit

MAX_OPERATIONS = 6


def normalized(value):
    return re.sub(r"\s+", " ", str(value).casefold()).strip()


def compatible_values(api, result):
    """Require explicit equal declarations; unknown never means compatible."""
    values, identities, missing = [], [], []
    for measurement in result['measurements']:
        oid = measurement['id']
        record = api.native.facts.get(oid)
        if record is None:
            missing.append(oid + ': not a native source measurement')
            continue
        data = record['data']
        fact = data['source_fact']
        context = fact.get('context') or {}
        conditions = context.get('conditions') or {}
        unit, status = effective_unit(fact)
        dimensions = {'benchmark': context.get('benchmark'), 'metric': fact.get('metric'), 'unit': unit,
                      **{key: conditions.get(key) for key in ['evaluation', 'population', 'protocol']}}
        absent = [key for key, value in dimensions.items() if not isinstance(value, str) or not value.strip()]
        quotes = ' '.join(q.get('quote', '') for q in context.get('quotes', []))
        # These are stored literal source declarations, not a new model's
        # assertion that the experiments were equivalent.
        unquoted = [key for key in ['benchmark', 'metric', 'evaluation', 'population', 'protocol']
                    if dimensions.get(key) and normalized(dimensions[key]) not in normalized(quotes)]
        if absent or unquoted or 'conflict' in status or fact.get('configuration_issues'):
            missing.append(oid + ': ' + ', '.join([*('missing '+k for k in absent),
                *('unquoted '+k for k in unquoted), *(['conflicting source'] if 'conflict' in status or fact.get('configuration_issues') else [])]))
            continue
        # Keep additional evaluation restrictions. Method identity may vary in a
        # method comparison; other source conditions cannot silently disappear.
        extras = {k: normalized(v) for k, v in conditions.items()
                  if k not in {'model', 'backbone', 'agent', 'method'} and v is not None}
        identities.append(json.dumps({'dimensions': {k: normalized(v) for k,v in dimensions.items()},
                                      'conditions': extras}, sort_keys=True))
        raw = data['value']
        if raw.get('kind') != 'printed' or not Decimal(raw['raw_decimal']).is_finite():
            missing.append(oid + ': not a finite printed value')
            continue
        values.append({'id': oid, 'paper_id': record['paper_id'], 'row': measurement['row'],
                       'value': raw['raw_decimal'], 'unit': unit, 'source': measurement['source']})
    if missing:
        return None, {'status': 'blocked', 'reason': 'Missing or conflicting source-declared compatibility details.', 'issues': missing}
    if len({v['paper_id'] for v in values}) < 2:
        return None, {'status': 'blocked', 'reason': 'A cross-paper operation needs measurements from at least two reporting papers.'}
    if len(set(identities)) != 1:
        return None, {'status': 'blocked', 'reason': 'Source-declared benchmarks, metrics, units, populations, protocols or evaluation conditions differ.'}
    return values, {'status': 'compatible', 'reason': 'Required source-declared dimensions match literally.',
                    'qualification': 'Source declarations and extraction remain qualified; this is not independent experimental replication.'}


def combine(api, result, scope):
    started = perf_counter()
    if scope.combine == 'separate':
        result['cross_source_guard'] = {'status': 'separate', 'operation': 'separate',
            'reason': 'Report each paper and its conditions separately; no cross-source numerical ranking or aggregate was requested.'}
        if len({m.get('source', {}).get('paper_id') for m in result['measurements']}) >= 2:
            _, check = compatible_values(api, result)
            result['cross_source_guard']['numerical_compatibility'] = check
        return (perf_counter()-started)*1000
    values, guard = compatible_values(api, result)
    guard['operation'] = scope.combine
    result['cross_source_guard'] = guard
    if values is None:
        return (perf_counter()-started)*1000
    # Do not average means or sum already-aggregated witnesses. Those need their
    # contributing populations, not just the two display measurements.
    if result.get('analytical'):
        guard.update(status='blocked', reason='Cross-paper reduction requires direct source values, not witnesses of an already aggregated population.')
        return (perf_counter()-started)*1000
    unit = values[0]['unit']
    if scope.combine == 'rank':
        ordered = sorted(values, key=lambda v: ((-1 if scope.combine_direction == 'higher' else 1)*Fraction(Decimal(v['value'])), v['id']))
        result['measurements'].sort(key=lambda m: next(i for i,v in enumerate(ordered) if v['id']==m['id']))
        guard['ranking'] = ordered
    else:
        total = sum((Fraction(Decimal(v['value'])) for v in values), Fraction())
        value = total / len(values) if scope.combine == 'mean' else total
        result['analytical'] = {'operation': scope.combine, 'scope': 'Cross-paper source-declared compatible values', 'groups': [{
            'keys': [], **quantity(value), 'unit': unit, 'contributing_count': len(values),
            'member_ids': [v['id'] for v in values], 'operation': scope.combine,
            'source': {'kind': 'database_computation', 'paper': 'Cross-paper calculation',
                       'paper_ids': sorted({v['paper_id'] for v in values})}, 'column': 'Compatible source values'}]}
    return (perf_counter()-started)*1000


def followup(api, task):
    """One typed passage retrieval, without another agent/model planning loop."""
    query = RetrievalQuery(question=task.question, kind='semantic', paper_ids=(task.paper_id,), labels=('passage',), limit=4)
    started = perf_counter()
    vector, embedding = api.question_embedding(query.question)
    embedding_ms = (perf_counter()-started)*1000
    started = perf_counter()
    plans = api.plans(query)
    selected = min((p for p in plans if p['eligible']), key=lambda p: (p['estimated_cost_units'], p['id']))
    planning_ms = (perf_counter()-started)*1000
    result = api.execute(query, selected['id'], vector)
    return result, {'label': 'Follow-up source passages', 'paper_id': task.paper_id, 'question': task.question,
        'plans': plans, 'selected': selected['id'], 'observed_ms': result['observed_ms'], 'work': result['work'],
        'vector_work': result['vector_work'], 'embedding': embedding, 'embedding_ms': embedding_ms, 'planning_ms': planning_ms}


def append_answer(answer, extra, prefix, paper=None):
    """Retain every executed numeric result and give its citations unique IDs."""
    answer['sources'].update({prefix + key: source for key, source in extra['sources'].items()})
    answer['sentences'].extend(sentence | {
        'text': (paper + ': ' if paper else '') + sentence['text'],
        'citations': [prefix + key for key in sentence['citations']],
    } for sentence in extra['sentences'])
    answer['limitations'].extend(extra.get('limitations', []))


def append_unavailable(answer, failures, papers):
    for index, failure in enumerate(failures):
        key = f'X{index+1}'
        name = papers[failure['paper_id']]['short_name']
        text = (name + ': The requested result was not established by the retrieved evidence. '
                'This does not establish that the paper never reports it; no proxy or zero was substituted.')
        answer['sources'][key] = {'kind': 'execution_status', 'text': text, 'record_ids': [],
            'source': {'kind': 'execution_status', 'paper': name, 'paper_id': failure['paper_id']},
            'requested_question': failure['question'], 'diagnostic': failure['message']}
        answer['sentences'].append({'text': text, 'citations': [key], 'quotes': [text]})
    if failures:
        answer['status'] = 'partial_evidence'


def run_multi(api, request, scope, info, started, resolution_ms):
    from evidence_planner.revamp.grounded_runtime import estimated_total_ms, merge

    responses, results, traces, failures, alternatives, numeric_results = [], [], [], [], [], []
    semantic_results = []
    for task in scope.multi_requests:
        remaining = MAX_OPERATIONS - len(traces)
        if not remaining:
            failures.append({'paper_id': task.paper_id, 'question': task.question, 'message': 'Operation budget exhausted.'})
            continue
        name = api.papers[task.paper_id]['short_name']
        child_started = perf_counter()
        focused = ' '.join(task.focus_excerpts) or task.original_excerpt or task.question
        child = api._run({'question': f'In {name}, {focused}', 'synthesize': False,
                          'measure_alternatives': request['measure_alternatives']},
                         allow_multi=False, paper_bound=task.paper_id, operation_budget=remaining, source_request=task)
        child.setdefault('timing', {}).setdefault('resolution_ms', (perf_counter()-child_started)*1000)
        responses.append(child)
        offset = len(traces)
        traces.extend(t | {'step': offset+i+1, 'paper_id': task.paper_id, 'question': task.question}
                      for i,t in enumerate(child.get('steps', [])))
        alternatives.extend(a | {'step': offset+a['step']} for a in child.get('alternatives', []))
        if child.get('status') != 'ok':
            failures.append({'paper_id': task.paper_id, 'question': task.question, 'message': child.get('message', 'Source request failed.')})
            continue
        results.append(child['result'])
        if child.get('query', {}).get('kind') == 'numerical' or (
            not child.get('query') and child['result']['measurements']
        ):
            numeric_results.append((name, child['result']))
        else:
            semantic_results.append(child['result'])
    used_followup = False
    if failures and len(traces) < MAX_OPERATIONS:
        failed = failures[0]
        task = next(t for t in scope.multi_requests if t.paper_id == failed['paper_id'] and t.question == failed['question'])
        used_followup = True
        try:
            result, trace = followup(api, task)
            results.append(result)
            traces.append(trace | {'step': len(traces)+1})
        except (ValueError, RuntimeError, httpx.HTTPError) as error:
            failed['followup_error'] = type(error).__name__
    result = merge(results)
    if failures and scope.combine != 'separate':
        result['cross_source_guard'] = {'status': 'blocked', 'operation': scope.combine,
            'reason': 'Some required source requests failed; combining the remaining subset would drop requested sources.'}
        combination_ms = 0
    else:
        combination_ms = combine(api, result, scope)
    result['subquery_failures'] = failures
    answer = None
    synthesis_ms = 0
    chart_info, chart_images = {'status': 'not_required', 'elapsed_ms': 0}, []
    retrieval_queries = [r.get('query', {}) for r in responses if r.get('query', {}).get('kind') in {'semantic', 'hybrid'}]
    if request['synthesize'] and result['cross_source_guard']['status'] != 'blocked' and any(
        set(q.get('labels', [])).intersection({'figure', 'chart_series'}) for q in retrieval_queries
    ):
        visual_query = RetrievalQuery(question=request['question'], kind='semantic',
            paper_ids=tuple(dict.fromkeys(t.paper_id for t in scope.multi_requests)),
            labels=('figure', 'chart_series'),
            region_ids=tuple(dict.fromkeys(rid for q in retrieval_queries for rid in q.get('region_ids', []))))
        chart_info, chart_images = api.chart_reader(api, request['question'], visual_query, result)
    if request['synthesize']:
        begin = perf_counter()
        from evidence_planner.revamp.synthesis import packet, render_numerical

        answer = {'status': 'executed_facts', 'sentences': [], 'sources': {}, 'limitations': [],
                  'method': 'source_scoped_database_rendering'}
        try:
            if semantic_results and result['cross_source_guard']['status'] != 'blocked':
                semantic_result = merge(semantic_results)
                semantic_result['cross_source_guard'] = result['cross_source_guard']
                if chart_images:
                    semantic_result['evidence'] = list({e['id']: e for e in [*semantic_result['evidence'],
                        *(e for e in result['evidence'] if e.get('kind') == 'visual_observation')]}.values())
                    answer = api.chart_synthesizer(request['question'], semantic_result, api.descriptor['generation_id'], chart_images)
                else:
                    answer = api.synthesizer(request['question'], semantic_result, api.descriptor['generation_id'])
        except (ValueError, RuntimeError, httpx.HTTPError) as error:
            answer = {'status': 'unavailable', 'sentences': [], 'limitations': ['Answer writing unavailable; executed source results are retained.'],
                      'sources': {}, 'error_type': type(error).__name__}
        if result['cross_source_guard']['status'] == 'compatible' and scope.combine != 'separate':
            append_answer(answer, render_numerical(result), 'R_')
        else:
            for index, (name, numeric_result) in enumerate(numeric_results):
                append_answer(answer, render_numerical(numeric_result), f'T{index+1}_', name)
        if result['cross_source_guard']['status'] == 'blocked':
            policy = packet(result)['G1']
            answer['sources']['G1'] = policy
            answer['sentences'].insert(0, {'text': 'Cross-paper numerical combination is unavailable: '
                + result['cross_source_guard']['reason'] + ' The individual source results are shown separately.',
                'citations': ['G1'], 'quotes': [policy['text']]})
            answer['status'] = 'partial_evidence'
        elif result['cross_source_guard'].get('numerical_compatibility', {}).get('status') == 'blocked':
            policy = packet(result)['G1']
            answer['sources']['G1'] = policy
            answer['sentences'].append({'text': 'The retrieved source declarations do not establish equivalent '
                'evaluations. These values are reported separately, without a pooled ranking or aggregate.',
                'citations': ['G1'], 'quotes': [policy['text']]})
        synthesis_ms = (perf_counter()-begin)*1000
        from evidence_planner.revamp.chart_answering import qualify_chart_answer

        answer = qualify_chart_answer(answer, chart_info)
        append_unavailable(answer, failures, api.papers)
        caveats = []
        if failures:
            caveats.append('Some requested source operations could not execute; any follow-up provides context only, not the missing numerical result.')
        if result['cross_source_guard']['status'] == 'blocked':
            caveats.append('Cross-paper numerical combination was blocked: ' + result['cross_source_guard']['reason'])
        if caveats:
            answer['limitations'] = list(dict.fromkeys([*answer.get('limitations', []), *caveats]))
            if answer['status'] == 'grounded_candidate':
                answer['status'] = 'partial_evidence'
    info = info | {'multi_source': {'requests': [t.model_dump() for t in scope.multi_requests],
            'maximum_operations': MAX_OPERATIONS, 'executed_operations': len(traces), 'followup_used': used_followup,
            'failures': failures, 'source_resolutions': [r.get('resolution', {}) for r in responses]},
            'compatibility': result['cross_source_guard'], 'chart_reading': chart_info}
    timing_keys = ['resolution_ms', 'embedding_ms', 'planning_ms', 'answer_context_ms', 'condition_context_ms']
    timing = {key: sum(r.get('timing', {}).get(key, 0) for r in responses) for key in timing_keys}
    timing['resolution_ms'] += resolution_ms
    if used_followup and traces and traces[-1].get('label') == 'Follow-up source passages':
        for key in ['embedding_ms', 'planning_ms']:
            timing[key] += traces[-1][key]
    timing.update(combination_ms=combination_ms, synthesis_ms=synthesis_ms, chart_reading_ms=chart_info['elapsed_ms'],
                  operator_ms=result['operator_ms'], materialization_ms=result['materialization_ms'],
                  estimated_operator_ms=estimated_total_ms(traces), result_overhead_ms=result.get('result_overhead_ms', 0),
                  total_ms=(perf_counter()-started)*1000)
    plans = [p | {'id': f"step{t['step']}:{p['id']}", 'label': api.papers[t['paper_id']]['short_name']+' · '+p['label']}
             for t in traces for p in t['plans']]
    return {'status': 'ok', 'headline': f"{len(traces)} operations across {len({t['paper_id'] for t in traces})} papers",
        'generation_id': api.descriptor['generation_id'], 'query': {'question': request['question'], 'kind': 'multi_source',
            'operation': scope.combine, 'requests': [t.model_dump() for t in scope.multi_requests]},
        'resolution': info, 'plans': plans, 'selected': ' + '.join(t['selected'] for t in traces), 'steps': traces,
        'result': result, 'alternatives': alternatives, 'answer': answer, 'timing': timing, 'cost_model': api.cost_model_info(),
        'qualification': 'Bounded retrieved-source coverage, not an exhaustive corpus result. Unknown compatibility is blocked; source extraction and semantic interpretation remain qualified.'}
