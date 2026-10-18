from copy import deepcopy

from evidence_planner.revamp.composite_units import metric_header, normalize
from evidence_planner.revamp.unit_publication import raw_values, validate_proofs


def fixture(
    header=("SR", "(%)", "(#812)"), raw="43.1", unit=None, issue="unit_not_established_in_local_scope"
):
    words = [
        {
            "id": str(i),
            "text": text,
            "bbox_pdf_top_left": [i * 20, 0 if i < 2 else 10, i * 20 + 10, 5 if i < 2 else 15],
        }
        for i, text in enumerate(header)
    ]
    fact = {
        "id": "f",
        "header": {"text": " ".join(header), "word_ids": [w["id"] for w in words]},
        "row_label": {"text": "Variant-A"},
        "value": {
            "kind": "printed",
            "raw_token": raw,
            "raw_decimal": raw.split("(")[0].strip(),
            "unit": unit,
        },
        "unit_issue": issue,
    }
    return {"words_by_page": {"1": words}, "text_items": []}, {
        "accepted": [fact],
        "cells": [deepcopy(fact)],
        "status": "partial",
        "quality": {"errors": ["conflicting_source_units"]},
    }


def test_multiline_percent_and_population_are_separated_without_changing_values():
    pack, table = fixture()
    result, changes = normalize(pack, table)
    assert len(changes) == 1 and result["accepted"][0]["value"]["unit"] == "percent"
    assert raw_values(table) == raw_values(result)
    assert result["status"] == "source_checked_candidate"
    validate_proofs(pack, result)


def test_population_annotation_does_not_establish_a_metric_unit():
    assert metric_header("Success (%) (n=1,234)") == "Success (%)"
    pack, table = fixture(header=("Website", "(#99)"), issue="header_unit_conflicts_with_value_or_model_unit")
    result, _ = normalize(pack, table)
    assert result["accepted"][0]["value"]["unit"] is None
    assert "conflict" not in result["accepted"][0]["unit_issue"]


def test_literal_conflict_and_other_quality_errors_are_preserved():
    pack, table = fixture(raw="43.1 seconds", unit="seconds")
    result, changes = normalize(pack, table)
    assert changes and result["accepted"][0]["value"]["unit"] is None
    from evidence_planner.revamp.source_quantities import effective_unit

    assert effective_unit(result["accepted"][0]) == (None, "conflicting_declared_unit")
    pack, table = fixture()
    table["quality"]["errors"].append("unresolved_configuration_alignment")
    result, _ = normalize(pack, table)
    assert result["status"] == "partial"
    assert result["quality"]["errors"] == ["unresolved_configuration_alignment"]


def test_relative_percentage_annotation_does_not_change_primary_seconds():
    pack, table = fixture(header=("Latency (seconds)", "(#10)"), raw="43.1 (+5%)", unit="seconds")
    result, _ = normalize(pack, table)
    assert result["accepted"][0]["value"]["unit"] == "seconds"
    assert raw_values(table) == raw_values(result)
