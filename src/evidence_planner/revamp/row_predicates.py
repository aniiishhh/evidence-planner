"""Compile literal source-field predicates to exact source row identities."""


def facets(catalog, column):
    group = catalog.columns[catalog.aliases[column]]
    fields = {"row", "row_group"}
    for row in group["rows"]:
        fields.update("field:" + f["header"] for f in catalog.row_data(row)["fields"])
    return {
        field: sorted({str(value) for row in group["rows"]
                       if (value := catalog.field(row, field)) is not None})
        for field in sorted(fields)
    }


def predicate_schema(catalog, columns):
    choices = []
    for column in columns:
        for field, values in facets(catalog, column["id"]).items():
            if values:
                choices.append({
                    "type": "object", "additionalProperties": False,
                    "required": ["column", "field", "values"],
                    "properties": {
                        "column": {"type": "string", "enum": [column["id"]]},
                        "field": {"type": "string", "enum": [field]},
                        "values": {"type": "array", "minItems": 1,
                                   "items": {"type": "string", "enum": values}},
                    },
                })
    return {"anyOf": choices} if choices else None


def apply(step, catalog):
    """AND predicates, OR exact values; retain explicit row selections as well.

    An empty intersection cannot be encoded as rows=[] because that means all.
    The bounded compiler reports it instead of broadening the query.
    """
    def domain(column):
        if column not in catalog.aliases:
            raise ValueError("Unknown source-field predicate column")
        group = catalog.columns[catalog.aliases[column]]
        return group["paper_id"], group["region_id"], group["block"]

    selected_domains = {domain(s.column) for s in step.selections}
    for predicate in step.row_predicates:
        if predicate.column not in catalog.aliases:
            raise ValueError("Unknown source-field predicate column")
        if domain(predicate.column) not in selected_domains:
            raise ValueError("Source-field predicates require the same native table block as a selected column")
        known = facets(catalog, predicate.column)
        if predicate.field not in known or not predicate.values or set(predicate.values) - set(known[predicate.field]):
            raise ValueError("Source-field predicates require offered literal field values")
    for selection in step.selections:
        predicates = [p for p in step.row_predicates if domain(p.column) == domain(selection.column)]
        if not predicates:
            if step.row_predicates:
                raise ValueError("A source union cannot leave a selected population unfiltered")
            continue
        group = catalog.columns[catalog.aliases[selection.column]]
        rows = {catalog.row_aliases[r] for r in selection.rows} if selection.rows else set(group["rows"])
        rows = {r for r in rows if all(
            r in catalog.columns[catalog.aliases[p.column]]["rows"]
            and catalog.field(r, p.field) in p.values for p in predicates
        )}
        if not rows:
            raise ValueError("No source rows satisfy the literal configuration predicates")
        selection.rows = sorted(catalog.row_alias[r] for r in rows)
