from copy import deepcopy

from evidence_planner.revamp.unit_normalization import definitions, normalize_table


def fixture(metric="win↑", values=("0.3", "0.7"), text="Metrics: Success Rate (win↑). win↑ is either 0 or 1 depending on success."):
    words = [{"id": "method", "text": "SteP", "bbox_pdf_top_left": [0, 0, 10, 5]},
             {"id": "metric", "text": metric, "bbox_pdf_top_left": [0, 10, 10, 15]}]
    pack = {"words_by_page": {"1": words}, "text_items": [{"id": "paper:definition", "text": text, "anchor_ids": []}]}
    cells = [{"id": str(i), "block": 0, "column": 1,
              "header": {"text": "SteP " + metric, "word_ids": ["method", "metric"]},
              "value": {"kind": "printed", "raw_decimal": v, "raw_token": v, "unit": "steps"},
              "unit_issue": None, "unit_evidence": {"method": "named_header_quantity"}} for i, v in enumerate(values)]
    return pack, {"accepted": cells, "cells": deepcopy(cells)}


def test_source_binary_definition_recovers_ratio_without_method_name_unit():
    pack, table = fixture()
    result, ledger = normalize_table(pack, table)
    assert len(ledger) == 2
    assert {f["value"]["unit"] for f in result["accepted"]} == {"ratio"}
    assert [f["value"]["raw_decimal"] for f in result["accepted"]] == ["0.3", "0.7"]
    assert table["accepted"][0]["value"]["unit"] == "steps"
    proof = result["accepted"][0]["unit_resolution"]["proof"][0]
    a, b = proof["char_span"]
    assert pack["text_items"][0]["text"][a:b] == proof["quote"]


def test_scale_alone_never_establishes_a_unit_and_bad_legacy_unit_is_retracted():
    pack, table = fixture(text="The methods are compared on a benchmark.")
    result, _ = normalize_table(pack, table)
    assert all(f["value"]["unit"] is None for f in result["accepted"])


def test_explicit_percent_threshold_plus_consistent_column_establishes_percent():
    pack, table = fixture(metric="ERR↓", values=("93.3", "2.4"), text="Models exhibit high ERR (> 60%) in these scenarios.")
    result, _ = normalize_table(pack, table)
    assert all(f["value"]["unit"] == "percent" for f in result["accepted"])
    pack, table = fixture(metric="ERR↓", text="Models exhibit high ERR (> 60%) in these scenarios.")
    result, _ = normalize_table(pack, table)
    assert all(f["value"]["unit"] is None for f in result["accepted"])


def test_different_metric_and_relative_percentage_do_not_supply_units():
    pack, table = fixture(metric="ERR↓", values=("30", "70"), text="SR (> 60%). ERR decreased by 25% relatively.")
    result, _ = normalize_table(pack, table)
    assert all(f["value"]["unit"] is None for f in result["accepted"])


def test_literal_percent_header_preserves_its_display_convention():
    pack, table = fixture(metric="%win↑")
    result, _ = normalize_table(pack, table)
    assert all(f["value"]["unit"] == "percent" for f in result["accepted"])
    assert not definitions({"text_items": [{"id": "x", "text": "Error fell by 20% relatively."}]})


def test_primary_percent_and_scaled_count_are_not_overwritten():
    pack, table = fixture(metric="Ratio", values=("44.4", "55.6"))
    for f in table["accepted"]:
        f["value"].update(unit="percent", raw_token=f["value"]["raw_decimal"] + "%")
    result, changes = normalize_table(pack, table)
    assert not changes
    assert all(f["value"]["unit"] == "percent" for f in result["accepted"])
    pack, table = fixture(metric="#Sample")
    for f in table["accepted"]:
        f["value"].update(unit="thousand_count", normalized_decimal="300", factor="1000")
    result, changes = normalize_table(pack, table)
    assert not changes
    assert result["accepted"][0]["value"]["factor"] == "1000"


def test_transposed_count_assertion_is_preserved():
    pack, table = fixture(metric="Website", text="Measured number of calls.")
    for f in table["accepted"]:
        f["value"]["unit"] = "count"
    result, changes = normalize_table(pack, table)
    assert not changes
    assert all(f["value"]["unit"] == "count" for f in result["accepted"])


def test_publication_rejects_tampered_definition_quote():
    import pytest

    from evidence_planner.revamp.unit_publication import validate_proofs

    pack, table = fixture()
    result, _ = normalize_table(pack, table)
    validate_proofs(pack, result)
    result["accepted"][0]["unit_resolution"]["proof"][0]["quote"] = "invented definition"
    with pytest.raises(ValueError, match="pinned text"):
        validate_proofs(pack, result)
