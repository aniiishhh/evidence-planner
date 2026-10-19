"""Executable condition binding and lossless logical-program normalization."""

from evidence_planner.revamp.attribute_access import predicates


def bind_conditions(step):
    """Old prose programs may be replayed, but never accepted as new inference."""
    if any(isinstance(condition, str) for condition in step.conditions):
        raise ValueError("Conditions must be executable source-field predicates, not prose")
    known = {p.model_dump_json() for p in step.row_predicates}
    for condition in step.conditions:
        if condition.model_dump_json() not in known:
            step.row_predicates.append(condition.model_copy(deep=True))
            known.add(condition.model_dump_json())


def continuation_columns(wire):
    """Only explicit source continuation links establish a column family."""
    parents = {c["region"]: c.get("continuation_of") for c in wire["columns"]}

    def root(region):
        seen = set()
        while parents.get(region):
            if region in seen:
                raise ValueError("Cyclic source continuation")
            seen.add(region)
            parent = parents[region]
            region = parent if parent.startswith("region:") else "region:" + parent
        return region

    families = {}
    for column in wire["columns"]:
        identity = (column["paper"], root(column["region"]), column["header"], column["metric"],
                    column["unit"], column["datatype"], column.get("section", ""))
        families.setdefault(identity, []).append(column["id"])
    return [aliases for aliases in families.values() if len(aliases) > 1]


def expand_population(step, wire):
    if step.population != "source_family":
        return
    if step.operation in {"difference", "percentage_point_change", "relative_change", "ratio", "compare"}:
        raise ValueError("Paired operands cannot expand to a whole source family")
    if any(s.rows for s in step.selections):
        raise ValueError("A whole source-family population cannot select a row subset")
    from evidence_planner.revamp.grounded_query import Selection

    selected = {s.column for s in step.selections}
    for aliases in continuation_columns(wire):
        seeds = [s for s in step.selections if s.column in aliases]
        if not seeds:
            continue
        filters = {tuple(sorted((p.attribute_id, p.state) for p in s.attribute_filters)) for s in seeds}
        if len(filters) != 1:
            raise ValueError("Continuation selections disagree on capability conditions")
        for alias in aliases:
            if alias not in selected:
                step.selections.append(Selection(column=alias, rows=[], attribute_filters=seeds[0].attribute_filters))
                selected.add(alias)


def prune_redundant_steps(program, catalog):
    """Remove only outputs already included by an identical executed population.

    Never equate different units, populations, operators, missingness or bounds.
    No values, question IDs, answers or model labels enter these rules.
    """
    def members(step):
        return {(catalog.aliases[s.column], catalog.row_aliases[row],
                 tuple(sorted((p.attribute_id, p.state) for p in predicates(step, s))))
                for s in step.selections for row in
                (s.rows or [catalog.row_alias[r] for r in catalog.columns[catalog.aliases[s.column]]["rows"]])}

    def plain(step):
        return not step.lower and not step.upper and not step.group_by and step.count_mode == "numeric"

    kept = []
    for step in program.steps:
        redundant = False
        population = members(step)
        for other in program.steps:
            if other is step:
                continue
            if (step.operation == "count" and other.operation == "mean"
                    and step.count_mode == other.count_mode == "numeric"
                    and step.group_by == other.group_by and step.lower == other.lower
                    and step.upper == other.upper and step.lower_inclusive == other.lower_inclusive
                    and step.upper_inclusive == other.upper_inclusive and population == members(other)):
                redundant = True  # Mean includes its exact contributing_count.
            if (step.operation == "lookup" and plain(step) and len(population) <= step.limit
                    and other.operation in {"difference", "percentage_point_change", "relative_change", "ratio"}
                    and plain(other) and population <= members(other)):
                redundant = True  # Paired output already names both operands.
            if step.operation == "lookup" and not step.group_by and not step.lower and not step.upper:
                # Literal source-list provenance and unmatched keys already
                # accompany the numerical membership operation.
                covered = {(catalog.aliases[m.source_column], catalog.row_aliases[r])
                           for m in other.source_memberships for r in m.source_rows}
                if (covered and not step.attribute_filters and not step.row_predicates
                        and all(not s.attribute_filters for s in step.selections)
                        and len(population) <= step.limit
                        and all((col, row) in covered for col, row, _ in population)):
                    redundant = True
        if not redundant:
            kept.append(step)
    program.steps = kept
