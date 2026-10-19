"""Resident payload statistics and explicit provenance fan-out for local cost estimates."""

from evidence_planner.revamp.attribute_access import predicates
from evidence_planner.storage import dumps


def attach(catalog, store):
    records = {
        **catalog.cells,
        **catalog.facts,
        **catalog.rows,
        **catalog.configs,
        **catalog.regions,
        **catalog.attribute_declarations,
    }
    catalog.record_bytes = {key: len(dumps(record)) for key, record in records.items()}
    catalog.record_bytes.update(catalog.attribute_member_bytes)
    anchors = {
        a
        for record in [*catalog.regions.values(), *catalog.attribute_declarations.values()]
        for a in record.get("anchor_ids", [])
    }
    for aid in anchors:
        catalog.record_bytes[aid] = len(dumps(store.get(aid)))
    catalog.source_bytes = {
        rid: catalog.record_bytes[rid] + sum(catalog.record_bytes[a] for a in r.get("anchor_ids", []))
        for rid, r in catalog.regions.items()
    }
    catalog.mean_record_bytes = {
        kind: sum(catalog.record_bytes[k] for k in group) / max(1, len(group))
        for kind, group in [("measurement", catalog.facts), ("cell", catalog.cells)]
    }
    for group in catalog.columns.values():
        group["average_record_bytes"] = sum(catalog.record_bytes[k] for k in group["record_ids"]) / max(
            1, group["count"]
        )
        group["average_row_bytes"] = sum(
            catalog.record_bytes[r] + catalog.record_bytes.get("configuration:" + r.removeprefix("row:"), 0)
            for r in group["rows"]
        ) / max(1, len(group["rows"]))


def numerical_bytes(api, query, plan):
    catalog = api.native
    entity, resources, attribute_rows = 0, set(), {}
    fetched = set()
    for selection in query.selections:
        conditions = predicates(query, selection)
        group = catalog.columns[catalog.aliases[selection.column]]
        kind = "measurement" if group["datatype"] == "number" else "cell"
        eligible = group["count"] - group["excluded_counts"]["missing"]
        early = (
            len(query.selections) == 1
            and not selection.rows
            and not query.lower
            and not query.upper
            and not query.group_by
            and query.operation in {"min", "max", "top_k"}
            and not conditions
            and not group["excluded_counts"]["ineligible"]
        )
        n = min(eligible, query.limit) if early else eligible
        key = ("scan", kind) if plan == "N_SCAN" else ("group", group["id"])
        if key not in fetched:
            entity += (
                api.store.stats["kinds"][kind] * catalog.mean_record_bytes[kind]
                if plan == "N_SCAN"
                else group["count"] * group["average_record_bytes"]
                if plan == "N_POST"
                else n * group["average_record_bytes"]
            )
            fetched.add(key)
        candidates = (
            {catalog.row_aliases[r] for r in selection.rows} if selection.rows else set(group["rows"])
        )
        if conditions:
            candidates = {
                r
                for r in candidates
                if all(
                    catalog.attribute_states[p.attribute_id].get(r) is (p.state == "present")
                    for p in conditions
                )
            }
        for predicate in conditions:
            attribute_rows.setdefault(predicate.attribute_id, set()).update(candidates)
        witnesses = min(
            len(candidates),
            2 if query.operation in {"count", "sum", "mean", "distinct", "count_distinct"} else query.limit,
        )
        entity += witnesses * group["average_row_bytes"]
        resources.add(group["region_id"])
    proofs = set()
    member_ids = set()
    attribute_ids = {p.attribute_id for s in query.selections for p in predicates(query, s)}
    for aid in attribute_ids:
        probes = set().union(
            *(
                {catalog.row_aliases[r] for r in s.rows}
                if s.rows
                else set(catalog.columns[catalog.aliases[s.column]]["rows"])
                for s in query.selections
                if any(p.attribute_id == aid for p in predicates(query, s))
            )
        )
        member_ids.update(
            catalog.attribute_membership_ids[aid][r]
            for r in (probes if plan == "N_POST" else catalog.attribute_membership_ids[aid])
            if r in catalog.attribute_membership_ids[aid]
        )
        for row in attribute_rows.get(aid, set()):
            proofs.update(catalog.attribute_member_declarations[aid].get(row, []))
    entity += sum(catalog.record_bytes[oid] for oid in member_ids)
    resource_bytes = sum(catalog.source_bytes[r] for r in resources)
    proof_bytes = sum(
        catalog.record_bytes[p]
        + sum(catalog.record_bytes[a] for a in catalog.attribute_declarations[p].get("anchor_ids", []))
        for p in proofs
    )
    return entity / 1048576, resource_bytes / 1048576, len(proofs), proof_bytes / 1048576


def attach_retrieval(api, reads):
    """Build generation-bound payload statistics once, without query answers."""
    from collections import Counter

    catalog = api.native
    api.region_measurement_counts = Counter()
    api.region_measurement_bytes = Counter()
    api.region_record_bytes = Counter()
    for records in (catalog.cells, catalog.facts, catalog.rows, catalog.configs, catalog.regions):
        for oid, record in records.items():
            rid = record['data'].get('region_id') or next(
                (p for p in record.get('parent_ids', []) if p.startswith('region:')), None)
            if rid and not rid.startswith('region:'):
                rid = 'region:' + rid
            if rid:
                api.region_record_bytes[rid] += catalog.record_bytes[oid]
                if record.get('kind') == 'measurement':
                    api.region_measurement_counts[rid] += 1
                    api.region_measurement_bytes[rid] += catalog.record_bytes[oid]
    api.vector_cost_stats = {}
    for rep in api.vectors.records:
        parent = reads.get(rep['parent_id'])
        regions = {r for r in rep.get('record_refs', []) if r.startswith('region:')}
        regions.update(link['other_id'] for link in reads.links(rep['parent_id'])
                       if link['support_status'] == 'document_source_link'
                       and link['other_id'].startswith('region:'))
        anchors = parent.get('anchor_ids', [])
        api.vector_cost_stats[rep['id']] = {
            'parent_bytes': len(dumps(parent)), 'regions': tuple(sorted(regions)),
            'anchor_bytes': len(dumps(reads.get(anchors[0]))) if anchors and not regions else 0,
            'figure': rep['label'] == 'figure',
        }


def retrieval_profile(api, query, eligible):
    """Expected payload/fan-out from metadata, never a pre-executed vector search.

    Distinct-region occupancy prevents k hits from counting the same large table
    k times. Hits are approximated as draws from the eligible metadata population;
    semantic locality remains an explicitly imperfect statistical assumption.
    """
    from collections import Counter

    count, hits = len(eligible), min(len(eligible), query.limit)
    regions, figure_regions = Counter(), Counter()
    parent_bytes = anchor_bytes = 0
    stats = getattr(api, 'vector_cost_stats', {})
    for oid in eligible:
        stat = stats.get(oid, {})
        parent_bytes += stat.get('parent_bytes', 0)
        anchor_bytes += stat.get('anchor_bytes', 0)
        regions.update(stat.get('regions', ()))
        if stat.get('figure'):
            figure_regions.update(stat.get('regions', ()))
    probability = {rid: 1 - (1 - min(1, n / max(1, count))) ** hits for rid, n in regions.items()}
    chart_probability = {rid: 1 - (1 - min(1, n / max(1, count))) ** hits for rid, n in figure_regions.items()}
    chart_probability.update({rid: 1 for rid in query.region_ids})
    join = query.kind == 'hybrid'
    return {
        'eligible': count, 'hits': hits,
        'parents_bytes': hits * parent_bytes / max(1, count),
        'source_bytes': hits * anchor_bytes / max(1, count) + sum(
            p * api.native.source_bytes.get(rid, 0) for rid, p in probability.items()),
        'chart_facts': sum(p * api.chart_fact_counts.get(rid, 0) for rid, p in chart_probability.items()),
        'join_regions': sum(probability.values()) if join else 0,
        'join_postings': sum(p * api.region_sizes.get(rid, 0) for rid, p in probability.items()) if join else 0,
        'join_posting_bytes': sum(p * getattr(api, 'region_record_bytes', {}).get(rid, 0)
                                  for rid, p in probability.items()) if join else 0,
        'join_measurements': sum(p * getattr(api, 'region_measurement_counts', {}).get(rid, 0)
                                 for rid, p in probability.items()) if join else 0,
        'join_measurement_bytes': sum(p * getattr(api, 'region_measurement_bytes', {}).get(rid, 0)
                                      for rid, p in probability.items()) if join else 0,
    }
