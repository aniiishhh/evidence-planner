"""Source-backed capability semijoins; missing membership never means false."""

from evidence_planner.storage import dumps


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
    if not step.attribute_filters:
        return None
    rows = set()
    for selection in step.selections:
        group = api.native.columns[api.native.aliases[selection.column]]
        rows.update(api.native.row_aliases[r] for r in selection.rows) if selection.rows else rows.update(group['rows'])
    matching, unknown = set(), 0
    for row in rows:
        outcomes = []
        for predicate in step.attribute_filters:
            state = api.native.attribute_states[predicate.attribute_id].get(row)
            outcomes.append(None if state is None else state is (predicate.state == 'present'))
        if False in outcomes:
            continue
        if None in outcomes:
            unknown += 1
        else:
            matching.add(row)
    return {'attributes': [{'attribute_id': p.attribute_id, 'name': api.native.attributes[p.attribute_id]['data']['name'],
                            'required_state': p.state} for p in step.attribute_filters],
            'candidate_configurations': len(rows), 'supported_matching_configurations': len(matching),
            'unknown_configurations': unknown, 'known_nonmatching_configurations': len(rows)-unknown-len(matching),
            'scope': 'source_supported_members_only', 'matching_row_ids': sorted(matching)}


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
        for row in summary['matching_row_ids']:
            oid = api.native.attribute_membership_ids[aid][row]
            declarations.update(rd.get(oid)['data']['declaration_ids'])
    evidence = []
    for did in sorted(declarations):
        record = rd.get(did)
        evidence.append({'id': did, 'kind': 'attribute_support', 'text': record['data']['quote'],
                         'source': api.source(record, rd),
                         'qualification': 'Literal source declaration; ownership is automatically agreed, not human verified.'})
    return evidence
