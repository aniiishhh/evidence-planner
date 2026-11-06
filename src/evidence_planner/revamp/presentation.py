"""Public workload examples and faithful, read-only execution explanations."""

from collections import Counter
from time import perf_counter

from evidence_planner.revamp.grounded_query import Step
from evidence_planner.revamp.source_adapter import digest, read

PRIMARY_ROUTES = ('N_POST', 'N_ORDER', 'P05', 'P06', 'P05_POST', 'P06_POST')
REFERENCE_ROUTES = ('N_SCAN', 'P05_SCAN', 'P06_SCAN')
WORKLOAD = 'data/revamp/corpus-v1/qa/final-demo-v1.json'


def public_workload(root):
    """Return prompts only; scoring references and intended routes stay private."""
    path = root / WORKLOAD
    if not path.exists():
        return None
    payload = read(path)
    questions = payload.get('questions', [])
    examples = [{key: q[key] for key in ('id', 'category', 'question', 'subcategory', 'evidence_mode') if key in q}
                for q in questions]
    if not examples or len({q['id'] for q in examples}) != len(examples):
        raise ValueError('Presentation workload has missing/duplicate question identities')
    featured = []
    for category in ('numerical', 'chart', 'semantic'):
        first = next((q for q in examples if q.get('category') == category), None)
        if first:
            featured.append(first['id'])
    return {'examples': examples, 'featured_ids': featured, 'count': len(examples),
            'category_counts': dict(Counter(q.get('category', 'other') for q in examples)),
            'status': payload.get('status', 'candidate'), 'path': WORKLOAD,
            'policy': 'Curated demonstration prompts. References are not runtime input.'}


def operation_summary(api, operation, step):
    """Describe the executed typed program, not an LLM-authored plan narrative."""
    def paper_name(pid):
        return api.papers.get(pid, {}).get('short_name', pid)

    if not isinstance(operation, Step):
        papers = operation.paper_ids or tuple(sorted({api.native.regions[r]['paper_id']
            for r in operation.region_ids if r in api.native.regions}))
        scope = [paper_name(pid) for pid in papers] or ['Entire research collection']
        labels = list(operation.labels) or ['all evidence types']
        action = 'Find evidence and linked measurements' if operation.kind == 'hybrid' else 'Find source evidence'
        if operation.region_ids:
            scope = scope + [f'{len(operation.region_ids)} selected source regions']
        return {'step': step, 'kind': operation.kind, 'operation': 'retrieve', 'scope': scope,
                'inputs': labels, 'filters': [], 'group_by': [], 'limit': operation.limit,
                'text': f"{action} in {', '.join(scope)}; search {', '.join(labels)}; return up to {operation.limit} hits."}
    inputs, scopes, filters = [], [], []
    for selection in operation.selections:
        group = api.native.columns[api.native.aliases[selection.column]]
        inputs.append({'column': selection.column, 'metric': group['header'], 'unit': group.get('unit')})
        scopes.append(paper_name(group['paper_id']))
        if selection.rows:
            names = [api.native.rows[api.native.row_aliases[r]]['data']['label'] for r in selection.rows]
            filters.append('Rows: ' + ', '.join(names))
        for predicate in selection.attribute_filters:
            record = api.native.attributes.get(predicate.attribute_id, {})
            name = record.get('data', {}).get('name', predicate.attribute_id)
            filters.append(name + (' present' if predicate.state == 'present' else ' absent'))
    for predicate in [*operation.row_predicates, *operation.conditions]:
        if not isinstance(predicate, str):
            filters.append(f"{predicate.field} {'in' if predicate.operator == 'in' else 'not in'} "
                           + ', '.join(predicate.values))
    for predicate in operation.attribute_filters:
        record = api.native.attributes.get(predicate.attribute_id, {})
        name = record.get('data', {}).get('name', predicate.attribute_id)
        filters.append(name + (' present' if predicate.state == 'present' else ' absent'))
    for membership in operation.source_memberships:
        filters.append(f'Source membership: {membership.source_column} → {membership.target_column}')
    if operation.lower:
        filters.append(('Value ≥ ' if operation.lower_inclusive else 'Value > ') + operation.lower)
    if operation.upper:
        filters.append(('Value ≤ ' if operation.upper_inclusive else 'Value < ') + operation.upper)
    if operation.operation == 'count':
        filters.append(f'Count {operation.count_mode} entries')
    scopes = list(dict.fromkeys(scopes))
    filters = list(dict.fromkeys(filters))
    text = f"{operation.operation.upper()}({', '.join(i['metric'] for i in inputs)}) in {', '.join(scopes)}."
    if filters:
        text += ' Keep ' + '; '.join(filters) + '.'
    if operation.group_by:
        text += ' Group by ' + ', '.join(operation.group_by) + '.'
    if operation.operation == 'top_k':
        text += f' Return the top {operation.limit}, {operation.direction} values preferred.'
    if operation.comparison:
        text += f' Row comparison: {operation.comparison}.'
    return {'step': step, 'kind': 'numerical', 'operation': operation.operation, 'scope': scopes,
            'inputs': inputs, 'filters': filters, 'group_by': list(operation.group_by),
            'limit': operation.limit, 'direction': operation.direction, 'comparison': operation.comparison,
            'count_mode': operation.count_mode, 'population': operation.population, 'text': text}


def compare_routes(api, operation, plans, selected, expected_signature, vector=None, *, step=1,
                   include_reference=False):
    """One post-selection diagnostic pass; never use hindsight to choose a route."""
    started = perf_counter()
    eligible = [p for p in plans if p['eligible'] and
                (include_reference or p['id'] in PRIMARY_ROUTES or p['id'] == selected)]
    # Deterministic shuffled measurement order is independent of predicted or
    # observed winners. This orders measurements only, never production routing.
    ordered = sorted(eligible, key=lambda p: digest([operation.model_dump(), p['id'], 'comparison-v1']))
    measurements = []
    for plan in ordered:
        try:
            result = api.execute(operation, plan['id'], vector)
            if result['signature'] != expected_signature:
                raise RuntimeError('Physical alternatives disagree for the same grounded selection')
            measurements.append({'plan': plan['id'], 'observed_ms': result['observed_ms'],
                                 'output_agrees': True, 'status': 'ok',
                                 'work': result['work'], 'vector_work': result['vector_work']})
        except ValueError as error:
            measurements.append({'plan': plan['id'], 'status': 'error', 'output_agrees': False,
                                 'error': str(error)[:250]})
    complete = bool(measurements) and all(m['status'] == 'ok' for m in measurements)
    by_id = {m['plan']: m for m in measurements}
    fastest = min(measurements, key=lambda m: (m['observed_ms'], m['plan'])) if complete else None
    selected_ms = by_id.get(selected, {}).get('observed_ms')
    regret = selected_ms / fastest['observed_ms'] if fastest and selected_ms is not None else None
    return {'step': step, 'selected': selected, 'fastest': fastest['plan'] if fastest else None,
            'selected_benchmark_ms': selected_ms, 'fastest_ms': fastest['observed_ms'] if fastest else None,
            'regret': regret, 'within_20_percent': regret <= 1.2 if regret is not None else None,
            'equivalent_outputs': complete, 'measurement_order': [p['id'] for p in ordered],
            'measurements': measurements, 'elapsed_ms': (perf_counter() - started) * 1000,
            'scope': 'primary_and_reference' if include_reference else 'primary_routes',
            'method': 'One randomized diagnostic pass after ordinary selected execution; resident indexes. '
                      'Single-sample timings are descriptive, not a controlled benchmark or cold-start test.'}
