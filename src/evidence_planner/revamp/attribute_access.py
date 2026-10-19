"""Source-backed capability semijoins; missing membership never means false."""

from evidence_planner.storage import dumps


def predicates(step, selection):
    """Conjoin population-wide predicates with this selection's own predicates."""
    unique = {}
    for predicate in [*step.attribute_filters, *getattr(selection, 'attribute_filters', [])]:
        previous = unique.get(predicate.attribute_id)
        if previous and previous.state != predicate.state:
            raise ValueError('Conflicting capability states for one source selection')
        unique[predicate.attribute_id] = predicate
    return list(unique.values())


def load(catalog, store):
    catalog.attributes = {r['id']: r for r in store.records('attribute')}
    catalog.attribute_declarations = {r['id']: r for r in store.records('attribute_declaration')}
    catalog.attribute_states = {aid: {} for aid in catalog.attributes}
    catalog.attribute_membership_ids = {aid: {} for aid in catalog.attributes}
    catalog.attribute_member_declarations = {aid: {} for aid in catalog.attributes}
    catalog.attribute_member_bytes = {}
    for record in store.records('attribute_membership'):
        data = record['data']
        catalog.attribute_states[data['attribute_id']][data['row_id']] = data['state']
        catalog.attribute_membership_ids[data['attribute_id']][data['row_id']] = record['id']
        catalog.attribute_member_declarations[data['attribute_id']][data['row_id']] = data['declaration_ids']
        catalog.attribute_member_bytes[record['id']] = len(dumps(record))


def wire(catalog, row_ids):
    papers = {catalog.rows[r]['paper_id'] for r in row_ids if 'paper_id' in catalog.rows[r]}
    # Older mock/test rows may carry paper only on native columns.
    papers.update(g['paper_id'] for g in catalog.columns.values() if set(g['rows']) & row_ids)
    output = []
    for aid, attribute in catalog.attributes.items():
        if attribute['paper_id'] not in papers:
            continue
        states = catalog.attribute_states[aid]
        output.append({'id': aid, 'name': attribute['data']['name'], 'paper': attribute['paper_id'],
            'memberships': {catalog.row_alias[r]: ('present' if states[r] else 'absent') if states.get(r) is not None else 'unknown'
                            for r in sorted(row_ids)},
            'declarations': [catalog.attribute_declarations[d]['data'] for d in attribute['data']['declaration_ids']],
            'qualification': 'Source-bound automatically agreed ownership. Unknown is not false; filtering executes in the database.'})
    return output


def coverage(api, step):
    if not any(predicates(step, s) for s in step.selections):
        return None
    rows, matching, unknown_rows, attributes, selections = set(), set(), set(), {}, []
    for selection in step.selections:
        conditions = predicates(step, selection)
        if not conditions:
            continue  # An unfiltered baseline does not establish capability coverage.
        group = api.native.columns[api.native.aliases[selection.column]]
        candidates = {api.native.row_aliases[r] for r in selection.rows} if selection.rows else set(group['rows'])
        rows.update(candidates)
        selected, unknown = set(), set()
        for row in candidates:
            outcomes = [None if (state := api.native.attribute_states[p.attribute_id].get(row)) is None
                        else state is (p.state == 'present') for p in conditions]
            if False in outcomes:
                continue
            if None in outcomes:
                unknown.add(row)
            else:
                selected.add(row)
        matching.update(selected)
        unknown_rows.update(unknown)
        for predicate in conditions:
            item = attributes.setdefault((predicate.attribute_id, predicate.state), {
                'attribute_id': predicate.attribute_id,
                'name': api.native.attributes[predicate.attribute_id]['data']['name'],
                'required_state': predicate.state, 'matching_row_ids': set()})
            item['matching_row_ids'].update(selected)
        selections.append({'column': selection.column, 'candidate_configurations': len(candidates),
                           'supported_matching_configurations': len(selected), 'unknown_configurations': len(unknown)})
    matching -= unknown_rows
    return {'attributes': [{**item, 'matching_row_ids': sorted(item['matching_row_ids'])} for item in attributes.values()],
            'candidate_configurations': len(rows), 'supported_matching_configurations': len(matching),
            'unknown_configurations': len(unknown_rows), 'known_nonmatching_configurations': len(rows)-len(unknown_rows)-len(matching),
            'selections': selections, 'scope': 'selection_scoped_source_memberships', 'matching_row_ids': sorted(matching)}


def matches(api, predicate, row, plan, rd, cache):
    aid = predicate.attribute_id
    rd.work['attribute_membership_probes'] += 1
    if plan == 'N_POST':
        oid = api.native.attribute_membership_ids[aid].get(row)
        state = rd.get(oid)['data']['state'] if oid else None
        rd.work['attribute_index_nested_loop_probes'] += 1
    else:
        if aid not in cache:
            members = {}
            for oid in rd.posting('parent', aid):
                record = rd.get(oid)
                if record['kind'] == 'attribute_membership':
                    members[record['data']['row_id']] = record['data']['state']
            cache[aid] = members
            rd.work['attribute_hash_build_rows'] += len(members)
        state = cache[aid].get(row)
        rd.work['attribute_hash_probes'] += 1
    if state is None:
        rd.work['attribute_unknown_configurations'] += 1
        return False
    return state is (predicate.state == 'present')


def source_evidence(api, summary, rd):
    if summary is None:
        return []
    declarations = set()
    for predicate in summary['attributes']:
        aid = predicate['attribute_id']
        for row in predicate.get('matching_row_ids', summary['matching_row_ids']):
            oid = api.native.attribute_membership_ids[aid][row]
            declarations.update(rd.get(oid)['data']['declaration_ids'])
    evidence = []
    for did in sorted(declarations):
        record = rd.get(did)
        evidence.append({'id': did, 'kind': 'attribute_support', 'text': record['data']['quote'],
                         'source': api.source(record, rd),
                         'qualification': 'Literal source declaration; ownership is automatically agreed, not human verified.'})
    return evidence
