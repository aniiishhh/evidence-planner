"""Literal source-unit resolution shared by ingestion and query execution."""

import re

UNIT_RULES = (
    ("milliseconds", r"\bmilliseconds?\b|\(\s*ms\s*\)"),
    ("seconds", r"\bseconds?\b|\(\s*s\s*\)"),
    ("minutes", r"\bminutes?\b|\(\s*min\s*\)"),
    ("percent", r"%|\bpercent(?:age)?\b"),
    ("USD", r"\$|\bUSD\b|\bdollars?\b"),
    ("steps", r"\bsteps\b|\(\s*step\s*\)"),
    ("ratio", r"\bratio\b|\bfraction\b"),
    ("count", r"#|\bcount\b|\bnumber of\b"),
)


def literal_unit(text):
    found = [unit for unit, pattern in UNIT_RULES if re.search(pattern, text, re.I)]
    if "steps" in found and "count" in found:
        found.remove("count")
    return found[0] if len(found) == 1 else None


def effective_unit(fact):
    """Prefer literal token/header/row units; preserve conflicting evidence as blocked."""
    header = literal_unit(fact["header"]["text"])
    identity_label = any(
        f.get("role") == "label"
        and re.search(
            r"\b(task|model|method|agent|system|configuration|dataset|benchmark)\b", f.get("header", ""), re.I
        )
        for f in fact.get("fields", [])
    )
    row = None if identity_label else literal_unit(fact["row_label"]["text"])
    raw = fact["value"].get("raw_token") or ""
    # Attached relative-change annotations have their own percent unit. They do not
    # change a primary steps/time/cost value into a percentage.
    main = re.match(
        r"^\s*\$?\s*[+−-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*(?:%|USD|milliseconds?|seconds?|minutes?|steps|ms\b)?",
        raw,
        re.I,
    )
    token = literal_unit(main.group() if main else "")
    candidates = {v for v in (header, row, token) if v}
    if len(candidates) > 1:
        return None, "conflicting_literal_units"
    if candidates:
        return candidates.pop(), "printed_source_unit"
    value = fact["value"].get("unit")
    evidence = fact.get("unit_evidence") or {}
    if (
        identity_label
        and evidence.get("source", {}).get("word_ids") == fact["row_label"].get("word_ids")
        and evidence
    ):
        value = None
    if fact.get("unit_issue") == "header_unit_conflicts_with_value_or_model_unit":
        return None, "conflicting_declared_unit"
    return value, "stored_unit" if value else "unresolved_unit"


