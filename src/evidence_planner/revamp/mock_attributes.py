"""Deterministic field-equality capabilities over generated configuration cells."""

from collections import defaultdict

from evidence_planner.revamp.source_adapter import digest

UNKNOWN = {"unknown", "n/a", "na", "-", "—", "not reported", ""}


def build(records, fields=("Planning", "Memory")):
    registry = {r["id"]: r for r in records}
    cells = defaultdict(list)
    domains = defaultdict(set)
    for record in records:
        if record["kind"] != "cell" or record["data"].get("role") != "configuration":
            continue
        data = record["data"]
        field = data["header"]["text"]
        value = data["source"]["text"].strip()
        if field not in fields or value.casefold() in UNKNOWN:
            continue
        cells[(record["paper_id"], field)].append(record)
        domains[(record["paper_id"], field)].add(value)
    additions = []
    for (pid, field), sources in sorted(cells.items()):
        declarations = {}
        for source in sources:
            data = source["data"]
            value = data["source"]["text"].strip()
            row = next(p for p in source["parent_ids"] if p.startswith("row:"))
            region = next(p for p in source["parent_ids"] if p.startswith("region:"))
            config = "configuration:" + row.removeprefix("row:")
            did = "attribute_declaration:" + digest(["generated_field", source["id"]])[:24]
            quote = data["source"]["text"]
            declarations[row] = did
            additions.append(
                {
                    "id": did,
                    "kind": "attribute_declaration",
                    "paper_id": pid,
                    "parent_ids": [source["id"], row, config, region],
                    "anchor_ids": registry[region]["anchor_ids"],
                    "data": {
                        "id": did,
                        "source": source["id"],
                        "char_span": [0, len(quote)],
                        "quote": quote,
                        "subject": registry[row]["data"]["label"],
                        "property": field,
                        "relation": "observed_field_value",
                        "field_header": field,
                        "field_value": value,
                        "synthetic": True,
                        "protocol": "generated-field-attributes-v1",
                        "qualification": "Generated source-cell truth; not PDF/VLM extraction.",
                    },
                }
            )
        for target in sorted(domains[(pid, field)]):
            aid = "attribute:" + digest([pid, "field_equality", field, target])[:24]
            additions.append(
                {
                    "id": aid,
                    "kind": "attribute",
                    "paper_id": pid,
                    "parent_ids": ["paper:" + pid],
                    "anchor_ids": [],
                    "data": {
                        "name": f"{field} = {target}",
                        "field_header": field,
                        "field_value": target,
                        "declaration_ids": sorted(declarations.values()),
                        "synthetic": True,
                        "scope": "source_local_generated_field_equality",
                    },
                }
            )
            for source in sources:
                row = next(p for p in source["parent_ids"] if p.startswith("row:"))
                did = declarations[row]
                config = "configuration:" + row.removeprefix("row:")
                oid = "attribute_membership:" + digest([aid, row])[:24]
                state = source["data"]["source"]["text"].strip() == target
                additions.append(
                    {
                        "id": oid,
                        "kind": "attribute_membership",
                        "paper_id": pid,
                        "parent_ids": [aid, row, config, did],
                        "anchor_ids": [],
                        "data": {
                            "attribute_id": aid,
                            "row_id": row,
                            "configuration_id": config,
                            "state": state,
                            "declaration_ids": [did],
                            "status": "generated_explicit_field_equality",
                            "synthetic": True,
                            "qualification": "Other printed categories are known nonmatches; unknown/missing field values have no membership.",
                        },
                    }
                )
    return sorted(additions, key=lambda r: r["id"])
