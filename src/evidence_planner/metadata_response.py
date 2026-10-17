"""Parse complete metadata responses without repairing substantive content."""

import json
import re


def parse_metadata_response(response):
    choice = response["response"]["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError("Metadata response is incomplete")
    raw = choice["message"].get("content")
    if not isinstance(raw, str):
        raise ValueError("Metadata response needs text content")
    raw = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
    if fenced:
        raw = fenced[1]
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Metadata response needs one JSON object")
    return value
