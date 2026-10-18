"""Validate source declarations and form explicit, unknown-preserving relational memberships."""

from collections import defaultdict

from evidence_planner.revamp.source_adapter import digest


def attribute_id(paper_id, name):
    return 'attribute:' + digest([paper_id, name.casefold()])[:24]


def overlay(records, outputs):
    registry = {r['id']: r for r in records}
    additions, properties, claims = {}, {}, defaultdict(list)
    for output in outputs:
        pid = output['paper_id']
        declarations = {}
        for declaration in output['declarations']:
            source = registry[declaration['source']]
            text = source['data'].get('text') or source['data'].get('raw_item', {}).get('text', '')
            start, end = declaration['char_span']
            if (source['kind'] != 'source_text' or source['paper_id'] != pid
                    or not 0 <= start < end <= len(text) or text[start:end] != declaration['quote']
                    or declaration['subject'] not in declaration['quote'] or declaration['property'] not in declaration['quote']):
                raise ValueError('Attribute declaration differs from pinned source')
            aid = attribute_id(pid, declaration['property'])
            prop = properties.setdefault(aid, {'name': declaration['property'], 'paper_id': pid, 'declaration_ids': []})
            prop['declaration_ids'].append(declaration['id'])
            declarations[declaration['id']] = declaration | {'attribute_id': aid}
            additions[declaration['id']] = {'id': declaration['id'], 'kind': 'attribute_declaration',
                'paper_id': pid, 'parent_ids': [declaration['source']], 'anchor_ids': source['anchor_ids'],
                'data': declaration | {'attribute_id': aid, 'protocol': output['protocol']}}
        agreed = {a['declaration']: set(a['agreed_rows']) for a in output['agreement']}
        for membership in output['memberships']:
            declaration = declarations[membership['declaration_id']]
            row = registry[membership['row_id']]
            if (row['kind'] != 'row' or row['paper_id'] != pid
                    or membership['state'] is not declaration['state']
                    or row['id'] not in agreed.get(declaration['id'], set())):
                raise ValueError('Membership lacks same-paper agreed source ownership')
            claims[(declaration['attribute_id'], row['id'])].append(declaration)
    for aid, prop in properties.items():
        additions[aid] = {'id': aid, 'kind': 'attribute', 'paper_id': prop['paper_id'],
                          'parent_ids': ['paper:' + prop['paper_id']], 'anchor_ids': [],
                          'data': {'name': prop['name'], 'declaration_ids': sorted(set(prop['declaration_ids'])),
                                   'scope': 'source_local_property_no_cross_paper_ontology'}}
    for (aid, row), declarations in claims.items():
        states = {d['state'] for d in declarations}
        dids = sorted({d['id'] for d in declarations})
        state = next(iter(states)) if len(states) == 1 else None
        oid = 'attribute_membership:' + digest([aid, row])[:24]
        config = 'configuration:' + row.removeprefix('row:')
        additions[oid] = {'id': oid, 'kind': 'attribute_membership', 'paper_id': registry[row]['paper_id'],
            'parent_ids': [aid, row, config, *dids], 'anchor_ids': sorted({a for d in dids for a in additions[d]['anchor_ids']}),
            'data': {'attribute_id': aid, 'row_id': row, 'configuration_id': config, 'state': state,
                     'declaration_ids': dids, 'status': 'agreed_source_binding' if state is not None else 'conflicting_source_bindings',
                     'qualification': 'Automatically agreed source ownership; missing and conflicting memberships remain unknown.'}}
    if registry.keys() & additions.keys():
        raise ValueError('Attribute overlay cannot replace an existing record')
    return sorted(additions.values(), key=lambda r: r['id'])
