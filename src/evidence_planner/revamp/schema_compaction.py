"""Lossless sharing of repeated JSON Schema fragments; no constraints are removed."""

import hashlib
import json
from collections import Counter
from copy import deepcopy


def compact_schema(original):
    source = deepcopy(original)
    old_definitions = source.pop("$defs", {})
    definitions, names, counts = {}, {}, Counter()

    def identity(node):
        return json.dumps(node, sort_keys=True, separators=(",", ":"))

    def children(node, visit):
        output = {}
        for key, value in node.items():
            if key in {"properties", "$defs"}:
                output[key] = {name: visit(schema) for name, schema in value.items()}
            elif key in {"items", "anyOf", "oneOf", "allOf", "additionalProperties"}:
                output[key] = visit(value)
            else:
                output[key] = value
        return output

    def count(node):
        if isinstance(node, list):
            for value in node:
                count(value)
        elif isinstance(node, dict):
            counts[identity(node)] += 1
            children(node, count)

    count(source)
    for definition in old_definitions.values():
        count(definition)

    def visit(node, *, root=False):
        if isinstance(node, list):
            return [visit(value) for value in node]
        if not isinstance(node, dict):
            return node
        output = children(node, visit)
        if root or set(output) == {"$ref"}:
            return output
        key = identity(node)
        name = "shared_" + hashlib.sha256(key.encode()).hexdigest()[:20]
        reference = {"$ref": "#/$defs/" + name}
        n, size = counts[key], len(identity(output))
        if n * size <= n * len(identity(reference)) + size + len(name) + 6:
            return output
        if key not in names:
            if name in old_definitions:
                raise ValueError("Schema definition namespace collision")
            names[key] = name
            definitions[name] = output
        return reference

    for name, definition in old_definitions.items():
        definitions[name] = visit(definition)
    result = visit(source, root=True)
    if definitions:
        result["$defs"] = definitions
    return result if len(json.dumps(result)) < len(json.dumps(original)) else deepcopy(original)
