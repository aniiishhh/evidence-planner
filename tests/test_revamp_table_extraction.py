"""M4 numerical fidelity, attribution guards and failure handling; no provider calls."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from evidence_planner.revamp.table_extraction import (
    ground_literal_labels,
    parse_printed,
    parse_response,
    reconstruct,
)


def example():
    words = [
        ("Model", [10, 10, 40, 20]), ("Success", [100, 10, 150, 20]),
        ("Method-A", [10, 40, 60, 50]), ("57.10%±0.20%", [100, 40, 150, 50]),
        ("Method-B", [10, 70, 60, 80]), ("-", [110, 70, 115, 80]),
    ]
    case = {"region_id": "paper-table-0", "paper_id": "paper",
            "words": [{"alias": f"w{i}", "id": f"original-word-{i}", "text": text,
                       "bbox_pdf_top_left": rect} for i, (text, rect) in enumerate(words)],
            "context": [{"id": "c0", "text": "Success rates (%) use automatic evaluation. Uncertainty is standard deviation."}]}
    proposal = {"blocks": [{"group_tokens": [], "columns": [
        {"header_tokens": ["w0"], "role": "label", "metric": None, "unit": None, "unit_quote": None, "direction": "unknown"},
        {"header_tokens": ["w1"], "role": "measurement", "metric": "success_rate", "unit": "percent", "unit_quote": "%", "direction": "unknown"}],
        "rows": [{"label_tokens": ["w2"], "cells": [["w2"], ["w3"]], "context_id": "automatic"},
                 {"label_tokens": ["w4"], "cells": [["w4"], ["w5"]], "context_id": "automatic"}]}],
        "contexts": [{"id": "automatic", "benchmark": None, "conditions": {"evaluator": "automatic"},
                      "quotes": [{"context_id": "c0", "quote": "Success rates (%) use automatic evaluation. Uncertainty is standard deviation."}]}], "issues": []}
    return case, proposal


def test_printed_values_uncertainty_and_missing_keep_their_source_meaning():
    case, proposal = example()
    result = reconstruct(case, proposal)
    first, missing = result["accepted"]
    assert first["value"]["raw_decimal"] == "57.10"
    assert first["value"]["uncertainty_token"] == "0.20"
    assert first["value"]["uncertainty_kind"] == "stddev"
    assert first["source"]["word_ids"] == ["original-word-3"]
    assert first["row_label"]["text"] == "Method-A"
    assert missing["value"]["kind"] == "missing" and missing["value"]["raw_decimal"] is None
    assert missing["value"]["missing_reason"] == "not_reported"


@pytest.mark.parametrize("text", ["34.9 36.4-4.3%", "5-10", "0.15-1.00", "NaN", "1e999", "1,2,3"])
def test_merged_values_ranges_and_unsupported_numbers_are_not_manufactured(text):
    assert parse_printed(text) is None


def test_change_annotations_are_not_uncertainty_and_abbreviations_are_not_exact_counts():
    value = parse_printed("36.4 −4.3%", "percent")
    assert value["value"]["raw_decimal"] == "36.4"
    assert value["value"]["uncertainty_token"] is None
    assert value["annotation"]["raw_token"] == "-4.3%"
    value = parse_printed("49 K", "count")
    assert value["value"]["raw_decimal"] == "49" and value["value"]["unit"] == "thousand_count"
    assert value["scale_qualifier"] == "abbreviated_printed_quantity_not_exact_underlying_count"
    assert parse_printed("$ 57.10")["value"]["unit"] == "USD"


def test_unknown_ids_fail_and_unsupported_context_is_retained_without_promoting_it():
    case, proposal = example()
    proposal["blocks"][0]["rows"][0]["cells"][1] = ["w999"]
    with pytest.raises(ValueError, match="PDF word ID"):
        reconstruct(case, proposal)
    _, proposal = example()
    proposal["contexts"][0]["quotes"][0]["quote"] = "Uses a human evaluator"
    result = reconstruct(case, proposal)
    assert len(result["accepted"]) == 2
    assert result["accepted"][0]["context"]["support_status"] == "unresolved"
    assert result["accepted"][0]["context"]["conditions"] == {}
    assert result["context_issues"][0]["reason"] == "context_quote_not_source_bound"


def test_wrong_row_and_reused_numeric_words_cannot_be_accepted_twice():
    case, proposal = example()
    proposal["blocks"][0]["rows"][1]["cells"][1] = ["w3"]
    result = reconstruct(case, proposal)
    assert len(result["accepted"]) == 1
    assert set(result["unresolved"][0]["reasons"]) >= {
        "numeric_value_and_row_label_not_aligned", "measurement_word_reused"}


def test_identical_source_word_claims_are_flagged_as_duplicates_not_new_results():
    case, proposal = example()
    proposal["blocks"][0]["rows"].append(deepcopy(proposal["blocks"][0]["rows"][0]))
    result = reconstruct(case, proposal)
    assert len(result["accepted"]) == 2 and not result["unresolved"]
    assert result["summary"]["duplicate_cell_proposals"] == 1
    assert result["duplicate_candidates"][0]["source_word_ids"] == ["original-word-3"]


def test_wrong_leaf_column_and_incorrect_unit_do_not_pass_literal_value_checks():
    case, proposal = example()
    case["words"][1]["bbox_pdf_top_left"] = [250, 10, 300, 20]
    proposal["blocks"][0]["columns"][1]["unit"] = "USD"
    result = reconstruct(case, proposal)
    assert not result["accepted"]
    assert "numeric_value_and_leaf_column_not_aligned" in result["unresolved"][0]["reasons"]
    assert "declared_unit_conflicts_with_printed_value" in result["unresolved"][0]["reasons"]


def test_an_unmarked_value_keeps_unknown_units_instead_of_inferring_percent():
    case, proposal = example()
    case["words"][3]["text"] = "57.10"
    proposal["blocks"][0]["columns"][1]["unit_quote"] = "Success rates"
    result = reconstruct(case, proposal)
    first = result["accepted"][0]
    assert first["value"]["raw_decimal"] == "57.10" and first["value"]["unit"] is None
    assert first["unit_issue"] == "unsupported_declared_unit_retained_as_unknown"


def test_a_truncated_response_is_never_salvaged_as_valid_json():
    import json
    _, proposal = example()
    raw = {"response": {"choices": [{"finish_reason": "length", "message": {"content": json.dumps(proposal)}}]}}
    with pytest.raises(ValueError, match="incomplete"):
        parse_response(raw)
    raw["response"]["choices"][0] = {"finish_reason": "stop", "message": {"content": "```json\n" + json.dumps(proposal) + "\n```"}}
    assert parse_response(raw) == proposal


def test_ragged_rows_cannot_silently_shift_values_to_neighboring_columns():
    case, proposal = example()
    broken = deepcopy(proposal)
    broken["blocks"][0]["rows"][0]["cells"].pop(0)
    with pytest.raises(ValidationError, match="declared columns"):
        reconstruct(case, broken)


def test_literal_labels_need_unique_source_grounding_and_never_modify_data_cells():
    case, proposal = example()
    proposal["blocks"][0]["columns"][1]["header_tokens"] = ["Success"]
    proposal["blocks"][0]["rows"][0]["label_tokens"] = ["Method-A"]
    with pytest.raises(ValueError, match="PDF word ID"):
        reconstruct(case, proposal)
    mapped, ledger = ground_literal_labels(case, proposal)
    assert mapped["blocks"][0]["rows"][0]["cells"] == proposal["blocks"][0]["rows"][0]["cells"]
    assert len(reconstruct(case, mapped)["accepted"]) == 2
    assert len(ledger["changes"]) == 2
    case["words"].append({**case["words"][1], "alias": "w999", "id": "another-original-word"})
    with pytest.raises(ValueError, match="Ambiguous"):
        ground_literal_labels(case, proposal)


def test_literal_numeric_cells_are_never_repaired_by_the_label_grounder():
    case, proposal = example()
    proposal["blocks"][0]["rows"][0]["cells"][1] = ["57.10%±0.20%"]
    with pytest.raises(ValueError, match="PDF word ID"):
        ground_literal_labels(case, proposal)
