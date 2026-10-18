"""Exact source-list population resolution, separate from physical numerical access.

No fuzzy singular/plural matching: unresolved keys remain visible. This resolves
literal schema identities at compilation; it is not a new costed join operator.
"""

import re
import unicodedata


def key(text):
    text = unicodedata.normalize("NFC", text).casefold().strip()
    # PDF line wrapping can separate the two sides of a printed hyphen.
    return re.sub(r"\s*-\s*", "-", text)


def tokens(text):
    parts = [key(p) for p in re.split(r"[,;]", text) if p.strip()]
    return parts if parts and all(re.fullmatch(r"[\w][\w.+-]*", p) for p in parts) else []


def offerings(catalog, columns):
    sources = {}
    for column in columns:
        group = catalog.columns[catalog.aliases[column["id"]]]
        if group["datatype"] != "text":
            continue
        rows = {}
        for row, oid in group["rows"].items():
            record = catalog.cells.get(oid)
            text = (record or {}).get("data", {}).get("source", {}).get("text", "")
            parsed = tokens(text)
            if parsed:
                rows[catalog.row_alias[row]] = {"keys": parsed, "source_cell": oid, "text": text}
        if any(len(r["keys"]) > 1 for r in rows.values()):
            sources[column["id"]] = rows
    relations = []
    for column in columns:
        target = catalog.columns[catalog.aliases[column["id"]]]
        if target["datatype"] != "number":
            continue
        labels = [key(catalog.row_data(r)["label"]) for r in target["rows"]]
        if len(labels) != len(set(labels)):
            continue  # A key must identify one configuration, not a guessed variant.
        for source_column, rows in sources.items():
            source = catalog.columns[catalog.aliases[source_column]]
            if source["paper_id"] != target["paper_id"] or source["region_id"] == target["region_id"]:
                continue
            all_keys = {k for row in rows.values() for k in row["keys"]}
            if all_keys.intersection(labels):
                relations.append({"target_column": column["id"], "source_column": source_column,
                                  "source_rows": rows, "matched_keys": sorted(all_keys.intersection(labels)),
                                  "unmatched_keys": sorted(all_keys.difference(labels)),
                                  "qualification": "Candidate literal identity relation; source captions establish its meaning. No fuzzy matching."})
    return relations


def schema(relations):
    return {"anyOf": [{
        "type": "object", "additionalProperties": False,
        "required": ["target_column", "source_column", "source_rows"],
        "properties": {
            "target_column": {"type": "string", "enum": [r["target_column"]]},
            "source_column": {"type": "string", "enum": [r["source_column"]]},
            "source_rows": {"type": "array", "minItems": 1,
                            "items": {"type": "string", "enum": sorted(r["source_rows"])}},
        },
    } for r in relations]}


def apply(step, catalog, relations):
    coverage, supports = [], []
    for membership in step.source_memberships:
        relation = next((r for r in relations if r["target_column"] == membership.target_column
                         and r["source_column"] == membership.source_column), None)
        if relation is None or not membership.source_rows or set(membership.source_rows) - relation["source_rows"].keys():
            raise ValueError("Source-list population must use an offered same-paper identity relation")
        if len(set(membership.source_rows)) != len(membership.source_rows):
            raise ValueError("Duplicate source-list row")
        selections = [s for s in step.selections if s.column == membership.target_column]
        if not selections:
            raise ValueError("Source-list population must constrain a selected numerical column")
        target = catalog.columns[catalog.aliases[membership.target_column]]
        wanted = {k for row in membership.source_rows for k in relation["source_rows"][row]["keys"]}
        row_keys = {key(catalog.row_data(row)["label"]): row for row in target["rows"]}
        matched = wanted.intersection(row_keys)
        for selection in selections:
            candidates = {catalog.row_aliases[r] for r in selection.rows} if selection.rows else set(target["rows"])
            candidates.intersection_update(row_keys[k] for k in matched)
            if not candidates:
                raise ValueError("No exact source-list keys match the selected target population")
            selection.rows = sorted(catalog.row_alias[row] for row in candidates)
        for row in membership.source_rows:
            oid = relation["source_rows"][row]["source_cell"]
            record = catalog.cells[oid]
            text = record["data"]["source"]["text"]
            supports.append({"id": f"{oid}@0:{len(text)}", "source_id": oid,
                             "paper_id": record["paper_id"], "char_span": [0, len(text)], "quote": text})
        coverage.append({"source_column": membership.source_column, "target_column": membership.target_column,
                         "matched_keys": sorted(matched), "unmatched_keys": sorted(wanted - row_keys.keys()),
                         "source_rows": membership.source_rows,
                         "qualification": "Exact source identifiers only; unmatched keys have no inferred result. Population resolution time is part of compilation, not the local operator cost model."})
    return coverage, supports
