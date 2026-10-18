"""Source-definition unit normalization; no magnitude-only or question-based inference."""

import re
from collections import defaultdict
from copy import deepcopy
from decimal import Decimal

from evidence_planner.revamp.source_adapter import digest

PROTOCOL = "source-definition-units-v1"
RULES = (
    ("milliseconds", r"\bmilliseconds?\b|\(\s*ms\s*\)"),
    ("seconds", r"\bseconds?\b|\(\s*s\s*\)"),
    ("minutes", r"\bminutes?\b|\(\s*min\s*\)"),
    ("percent", r"%|\bpercent(?:age)?\b"),
    ("USD", r"\$|\bUSD\b|\bdollars?\b"),
    # Singular/mixed-case method names such as SteP are not quantity units.
    ("steps", r"\bsteps\b|\(\s*step\s*\)"),
    ("ratio", r"\bratio\b|\bfraction\b"),
    ("count", r"(?:^|\s)#\s*[A-Za-z]+|\bcount\b|\bnumber of\b"),
)


def alias(text):
    return re.sub(r"[↑↓\s]", "", text).casefold()


def literal(text):
    units = {u for u, p in RULES if re.search(p, text, re.I)}
    if "steps" in units:
        units.discard("count")
    return next(iter(units)) if len(units) == 1 else None


def definitions(pack):
    found = defaultdict(list)
    for item in pack["text_items"]:
        field = "text" if item.get("text") else "raw_item.text"
        text = item.get("text") or item.get("raw_item", {}).get("text", "")
        labels = {}
        for m in re.finditer(r"([A-Za-z][A-Za-z -]{2,70})\s*\(([#\w-]+[↑↓]?)\)", text):
            labels[alias(m[2])] = (m[1].strip(), m.span())

        def emit(name, kind, match, extra=None):
            proof = {"source_text_id": item["id"], "source_field": field,
                     "quote": match.group(), "char_span": list(match.span()),
                     "anchor_ids": item.get("anchor_ids", []), "kind": kind, **(extra or {})}
            found[alias(name)].append(proof)

        for m in re.finditer(r"(?<!\w)([#\w-]+[↑↓]?)\s+is\s+(?:either\s+)?0\s+or\s+1\b", text, re.I):
            label, span = labels.get(alias(m[1]), ("", None))
            unit = "ratio" if re.search(r"rate|probability|accuracy|proportion", label, re.I) else "dimensionless"
            emit(m[1], "binary_indicator_definition", m, {"unit": unit,
                "metric_label": label, "label_char_span": list(span) if span else None,
                "label_quote": text[span[0]:span[1]] if span else None})
        # A percentage threshold tied to a named metric establishes a presentation
        # convention. A relative-change percentage elsewhere in prose does not.
        for m in re.finditer(r"\b([A-Z][A-Z0-9_-]{1,15})s?\s*\(\s*(?:[<>≤≥]|>=|<=)\s*\d+(?:\.\d+)?\s*%\s*\)", text):
            emit(m[1], "explicit_metric_percentage_threshold", m, {"unit": "percent"})
    return dict(found)


def leaf_header(fact, words):
    selected = [words[wid] for wid in fact["header"].get("word_ids", []) if wid in words]
    if not selected:
        return {"text": fact["header"]["text"], "word_ids": [], "boxes": []}
    bottom = max(w["bbox_pdf_top_left"][3] for w in selected)
    leaf = sorted((w for w in selected if abs(w["bbox_pdf_top_left"][3] - bottom) < 2.5),
                  key=lambda w: w["bbox_pdf_top_left"][0])
    return {"text": " ".join(w["text"] for w in leaf), "word_ids": [w["id"] for w in leaf],
            "boxes": [w["bbox_pdf_top_left"] for w in leaf]}


def normalize_table(pack, table, declarations=None):
    result = deepcopy(table)
    declarations = definitions(pack) if declarations is None else declarations
    words = {w["id"]: w for page in pack["words_by_page"].values() for w in page}
    columns = defaultdict(list)
    for fact in result["accepted"]:
        columns[(fact["block"], fact["column"])].append(fact)
    ledger = []
    for group in columns.values():
        leaf = leaf_header(group[0], words)
        direct = literal(leaf["text"]) if leaf["word_ids"] else None
        declared = declarations.get(alias(leaf["text"]), [])
        numeric = [Decimal(f["value"]["raw_decimal"]) for f in group if f["value"]["kind"] == "printed"]
        proposal, evidence, method = None, [], None
        if direct:
            proposal, evidence, method = direct, [{"kind": "literal_leaf_header", "source": leaf}], "literal_leaf_header"
        elif numeric:
            binary = [d for d in declared if d["kind"] == "binary_indicator_definition"]
            percentage = [d for d in declared if d["kind"] == "explicit_metric_percentage_threshold"]
            if binary and min(numeric) >= 0 and max(numeric) <= 1:
                units = {d["unit"] for d in binary}
                if len(units) == 1:
                    proposal, evidence, method = next(iter(units)), binary, "explicit_binary_metric_definition"
            elif percentage and min(numeric) >= 0 and 1 < max(numeric) <= 100:
                proposal, evidence, method = "percent", percentage, "explicit_metric_percentage_convention"
        for fact in group:
            old = {"unit": fact["value"].get("unit"), "unit_issue": fact.get("unit_issue"),
                   "unit_evidence": fact.get("unit_evidence")}
            unit, proof, rule = proposal, evidence, method
            # The primary printed value wins over a broad metric label (e.g.
            # Ratio with 44.4%). Preserve already parsed K/M scale conversions.
            raw = fact["value"].get("raw_token", "")
            if re.match(r"^\s*[+−-]?\d+(?:\.\d+)?\s*%", raw):
                if old["unit"] == "percent":
                    continue
            if unit == "count" and old["unit"] in {"thousand_count", "million_count"}:
                continue
            if unit is None:
                prior = fact.get("unit_evidence") or {}
                # A transposed table can establish count in a ROW header. Only
                # retract the known ambiguous singular-method steps assertion.
                if prior.get("method") == "named_header_quantity" and old["unit"] == "steps" and literal(leaf["text"]) is None:
                    rule, proof = "retract_unsupported_name_based_unit", [{"kind": "source_leaf_has_no_quantity_unit", "source": leaf}]
                else:
                    continue
            if old["unit"] == unit and not old["unit_issue"]:
                continue
            resolution = {"protocol": PROTOCOL, "method": rule, "unit": unit,
                          "metric_leaf": leaf, "proof": proof, "previous": old}
            fact["value"]["unit"] = unit
            fact["value"].update(normalized_unit=unit, normalized_decimal=fact["value"]["raw_decimal"] if unit else None,
                                 factor="1" if unit else None)
            fact["unit_issue"] = None if unit else "unit_not_established_in_source_leaf"
            fact["unit_evidence"] = {"unit": unit, "method": rule, "source": leaf,
                                     "declarations": proof} if unit else None
            fact["unit_resolution"] = resolution
            ledger.append({"cell_id": fact["id"], "old_unit": old["unit"], "new_unit": unit,
                           "method": rule, "proof_sha256": digest(resolution)})
    accepted = {f["id"]: f for f in result["accepted"]}
    result["cells"] = [deepcopy(accepted.get(c["id"], c)) for c in result["cells"]]
    result["unit_normalization"] = {"protocol": PROTOCOL, "changes": ledger,
        "policy": "Original numeric strings never change; definitions/headers are source-bound; range checks only validate explicit evidence."}
    return result, ledger
