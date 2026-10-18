"""Resident payload statistics and explicit provenance fan-out for local cost estimates."""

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
    entity, resources, rows = 0, set(), set()
    fetched = set()
    for selection in query.selections:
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
            and not query.attribute_filters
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
        if query.attribute_filters:
            candidates = {
                r
                for r in candidates
                if all(
                    catalog.attribute_states[p.attribute_id].get(r) is (p.state == "present")
                    for p in query.attribute_filters
                )
            }
        rows.update(candidates)
        witnesses = min(
            len(candidates),
            2 if query.operation in {"count", "sum", "mean", "distinct", "count_distinct"} else query.limit,
        )
        entity += witnesses * group["average_row_bytes"]
        resources.add(group["region_id"])
    proofs = set()
    member_ids = set()
    for predicate in query.attribute_filters:
        aid = predicate.attribute_id
        probes = set().union(
            *(
                {catalog.row_aliases[r] for r in s.rows}
                if s.rows
                else set(catalog.columns[catalog.aliases[s.column]]["rows"])
                for s in query.selections
            )
        )
        member_ids.update(
            catalog.attribute_membership_ids[aid][r]
            for r in (probes if plan == "N_POST" else catalog.attribute_membership_ids[aid])
            if r in catalog.attribute_membership_ids[aid]
        )
        for row in rows:
            proofs.update(catalog.attribute_member_declarations[aid].get(row, []))
    entity += sum(catalog.record_bytes[oid] for oid in member_ids)
    resource_bytes = sum(catalog.source_bytes[r] for r in resources)
    proof_bytes = sum(
        catalog.record_bytes[p]
        + sum(catalog.record_bytes[a] for a in catalog.attribute_declarations[p].get("anchor_ids", []))
        for p in proofs
    )
    return entity / 1048576, resource_bytes / 1048576, len(proofs), proof_bytes / 1048576
