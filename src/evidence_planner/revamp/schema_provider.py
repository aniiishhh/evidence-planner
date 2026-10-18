"""Versioned transport fix for tables without any eligible context paragraphs."""

import json

from evidence_planner.revamp.fast_provider import FastProvider


def table_schema(payload):
    actual = json.loads(json.dumps(payload))
    definition = actual.get("response_format", {}).get("json_schema", {}).get("schema", {})
    context_id = definition.get("$defs", {}).get("Quote", {}).get("properties", {}).get("context_id", {})
    if context_id.get("enum") == []:
        # DeepInfra rejects impossible definitions even when the parent list is empty.
        # No paragraph exists: prohibit contexts entirely rather than inventing an ID.
        context_id.pop("enum")
        definition["properties"]["contexts"]["maxItems"] = 0
    return actual


class TableProvider(FastProvider):
    def request(self, endpoint, payload, **kwargs):
        return super().request(endpoint, table_schema(payload) | {"max_tokens": 30000}, **kwargs)
