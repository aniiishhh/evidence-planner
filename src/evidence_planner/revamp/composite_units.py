"""Resolve literal metric units separately from parenthesized population counts."""

import re
from copy import deepcopy

from evidence_planner.revamp.unit_normalization import literal

PROTOCOL = "composite-header-units-v2"
POPULATION = re.compile(r"\(\s*(?:#\s*|[nN]\s*=\s*)\d[\d,\s]*\)")


def metric_header(text):
    return POPULATION.sub("", text).strip()


def source_header(fact, words):
    selected = [words[wid] for wid in fact["header"].get("word_ids", []) if wid in words]
    selected.sort(key=lambda w: (round(w["bbox_pdf_top_left"][3] / 3), w["bbox_pdf_top_left"][0]))
    return {
        "text": " ".join(w["text"] for w in selected),
        "word_ids": [w["id"] for w in selected],
        "boxes": [w["bbox_pdf_top_left"] for w in selected],
    }


def normalize(pack, table):
    result = deepcopy(table)
    words = {w["id"]: w for page in pack["words_by_page"].values() for w in page}
    changes = []
    for fact in result["accepted"]:
        # A population count is often on a lower line than the unit. Use the
        # complete source-bound header path, not just its lowest line.
        leaf = source_header(fact, words)
        annotations = list(POPULATION.finditer(leaf["text"]))
        if not annotations or not leaf["word_ids"]:
            continue
        unit = literal(metric_header(leaf["text"]))
        old_value = deepcopy(fact["value"])
        old_issue, old_evidence = fact.get("unit_issue"), fact.get("unit_evidence")
        if unit is None and not (old_issue and "conflict" in old_issue):
            continue
        # Primary printed units remain authoritative; a percentage in a trailing
        # relative-change annotation is not the unit of the primary number.
        primary = re.match(
            r"^\s*\$?\s*[+−-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*(?:%|USD|milliseconds?|seconds?|minutes?|steps|ms\b)?",
            fact["value"].get("raw_token") or "",
            re.I,
        )
        token_unit = literal(primary.group()) if primary else None
        conflict = bool(unit and token_unit and unit != token_unit)
        if unit == "count" and old_value.get("unit") in {"thousand_count", "million_count"}:
            continue
        if conflict:
            unit, new_issue = None, "header_unit_conflicts_with_value_or_model_unit"
        elif unit is None:
            # No unit is supplied by a population annotation. Preserve any
            # independently established row/token quantity rather than guessing.
            if token_unit:
                continue
            row_unit = literal(fact["row_label"]["text"])
            if row_unit:
                continue
            new_issue = "unit_not_established_after_population_annotation"
        else:
            new_issue = None
        if old_value.get("unit") == unit and old_issue == new_issue:
            continue
        fact["value"].update(
            unit=unit,
            normalized_unit=unit,
            normalized_decimal=fact["value"].get("raw_decimal") if unit else None,
            factor="1" if unit else None,
        )
        fact["unit_issue"] = new_issue
        proof = {"kind": "literal_header_with_population_annotations", "source": leaf}
        fact["unit_evidence"] = (
            {"unit": unit, "method": PROTOCOL, "source": leaf, "metric_header": metric_header(leaf["text"])}
            if unit
            else None
        )
        fact["unit_resolution"] = {
            "protocol": PROTOCOL,
            "method": "separate_population_annotations",
            "unit": unit,
            "metric_leaf": leaf,
            "proof": [proof],
            "population_annotations": [
                {"quote": m.group(), "char_span": list(m.span())} for m in annotations
            ],
            "previous": {"value": old_value, "unit_issue": old_issue, "unit_evidence": old_evidence},
        }
        changes.append(
            {
                "cell_id": fact["id"],
                "old_unit": old_value.get("unit"),
                "unit": unit,
                "old_issue": old_issue,
                "unit_issue": new_issue,
            }
        )
    accepted = {f["id"]: f for f in result["accepted"]}
    result["cells"] = [deepcopy(accepted.get(c["id"], c)) for c in result["cells"]]
    if changes:
        errors = result.get("quality", {}).get("errors", [])
        if (
            any("conflict" in (f.get("unit_issue") or "") for f in result["accepted"])
            and "conflicting_source_units" not in errors
        ):
            result["quality"]["errors"] = [*errors, "conflicting_source_units"]
            if result.get("status") == "source_checked_candidate":
                result["status"] = "partial"
        if "conflicting_source_units" in errors and not any(
            "conflict" in (f.get("unit_issue") or "") for f in result["accepted"]
        ):
            result["quality"]["errors"] = [e for e in errors if e != "conflicting_source_units"]
            if not result["quality"]["errors"] and result.get("status") == "partial":
                result["status"] = "source_checked_candidate"
        result["composite_unit_normalization"] = {
            "protocol": PROTOCOL,
            "changes": changes,
            "policy": "Literal source units only; population sizes never establish a measurement unit. Raw numbers are unchanged.",
        }
    return result, changes
