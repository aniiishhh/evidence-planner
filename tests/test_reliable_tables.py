"""Reliable-table hardening boundaries; provider calls are injected fakes."""

import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from evidence_planner.revamp.reliable_tables import (
    Proposal,
    header_unit,
    matrix_proposal,
    repair_context_references,
    resolve_metadata,
    run_pipeline,
)
from evidence_planner.revamp.table_extraction import reconstruct


def example():
    case = {"paper_id": "p", "region_id": "p-table-0", "source_anchor": {},
            "context": [{"id": "c0", "source_ref": "caption", "text": "Table of results."},
                        {"id": "c1", "source_ref": "paragraph", "text": "Average steps are measured over completed tasks."}],
            "words": [{"id": f"original-{i}", "alias": f"w{i}", "text": text, "bbox_pdf_top_left": rect}
                      for i, (text, rect) in enumerate([
                          ("Model", [10, 10, 50, 20]), ("Average Steps", [100, 10, 170, 20]),
                          ("A", [10, 40, 30, 50]), ("7.70", [110, 40, 130, 50])])]}
    p = {"blocks": [{"label_header_tokens": ["w0"], "group_tokens": [],
                     "columns": [{"column_id": "c7", "header_tokens": ["w1"], "role": "measurement",
                                  "metric": "average_steps", "unit": None, "unit_quote": None, "direction": "unknown"}],
                     "rows": [{"label_tokens": ["w2"], "context_id": None,
                               "cells": [{"column_id": "c7", "tokens": ["w3"]}]}]}],
         "contexts": [], "issues": []}
    return case, p


def test_column_ids_prevent_missing_or_duplicate_cells_from_shifting_values():
    _, p = example()
    p["blocks"][0]["rows"][0]["cells"][0]["column_id"] = "c0"
    with pytest.raises(ValidationError, match="declared column"):
        Proposal.model_validate(p)
    _, p = example()
    p["blocks"][0]["rows"][0]["cells"] *= 2
    with pytest.raises(ValidationError, match="declared column"):
        Proposal.model_validate(p)


def test_sparse_columns_are_order_independent_and_label_is_not_requested_twice():
    _, p = example()
    matrix = matrix_proposal(p)
    assert matrix["blocks"][0]["rows"][0]["cells"] == [["w2"], ["w3"]]
    assert len(p["blocks"][0]["columns"]) == 1


@pytest.mark.parametrize("text,unit", [("Average Steps", "steps"), ("avg #steps (↓)", "steps"),
                                        ("κ", "dimensionless"), ("Cohen Kappa", "dimensionless"),
                                        ("Latency (seconds)", "seconds")])
def test_headers_establish_units_without_a_model_or_numeric_magnitude(text, unit):
    assert header_unit(text)[0] == unit
    assert header_unit("Success Rate") is None
    assert header_unit("Accuracy") is None


def test_unit_fix_preserves_precision_and_every_nonunit_numeric_field():
    case, p = example()
    old = reconstruct(case, matrix_proposal(p))
    new = resolve_metadata(case, old)
    assert old["accepted"][0]["value"]["unit"] is None
    assert new["accepted"][0]["value"]["unit"] == "steps"
    assert new["accepted"][0]["value"]["raw_decimal"] == "7.70"
    assert new["accepted"][0]["unit_evidence"]["source"]["word_ids"] == ["original-1"]


def test_exact_quote_reference_can_be_corrected_but_ambiguous_or_invented_quotes_cannot():
    case, _ = example()
    p = {"contexts": [{"quotes": [{"context_id": "c0", "quote": "Average steps are measured"}]}]}
    fixed, ledger = repair_context_references(case, p)
    assert fixed["contexts"][0]["quotes"][0]["context_id"] == "c1" and len(ledger) == 1
    assert p["contexts"][0]["quotes"][0]["context_id"] == "c0"
    case["context"].append({"id": "c2", "text": case["context"][1]["text"]})
    assert not repair_context_references(case, p)[1]
    p["contexts"][0]["quotes"][0]["quote"] = "Invented support"
    assert not repair_context_references(case, p)[1]


def test_retry_is_automatic_bounded_and_never_repairs_numbers(monkeypatch):
    import evidence_planner.revamp.reliable_tables as module
    case, p = example()
    monkeypatch.setattr(module, "request", lambda case, feedback=None: {"feedback": feedback})
    calls = []
    def send(payload):
        calls.append(payload)
        content = "{" if len(calls) == 1 else json.dumps(p)
        return {"response": {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}}
    result = run_pipeline(case, send)
    assert len(calls) == 2 and result["status"] == "source_checked_candidate"
    assert calls[1]["feedback"] == ["invalid_or_incomplete_schema_or_source_selection"]
    assert result["accepted"][0]["value"]["raw_decimal"] == "7.70"
    def fail(payload):
        raise RuntimeError("Request failed")
    result = run_pipeline(case, fail)
    assert len(result["attempts"]) == 2 and result["status"] == "quarantined"


def test_an_omitted_source_quantity_triggers_a_coverage_error(monkeypatch):
    import evidence_planner.revamp.reliable_tables as module
    case, p = example()
    case["words"].append({"alias": "w4", "id": "missed", "text": "99.3", "bbox_pdf_top_left": [110, 70, 140, 80]})
    monkeypatch.setattr(module, "request", lambda case, feedback=None: {})
    raw = {"response": {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(p)}}]}}
    result = run_pipeline(case, lambda payload: deepcopy(raw))
    assert result["status"] == "partial" and len(result["attempts"]) == 2
    assert result["quality"]["unassigned_quantity_word_ids"] == ["missed"]


def test_a_successful_first_pass_does_not_pay_for_a_formatter_or_second_model(monkeypatch):
    import evidence_planner.revamp.reliable_tables as module
    case, p = example()
    monkeypatch.setattr(module, "request", lambda case, feedback=None: {})
    calls = []
    def send(payload):
        calls.append(payload)
        return {"response": {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(p)}}]}}
    result = run_pipeline(case, send)
    assert len(calls) == 1 and result["status"] == "source_checked_candidate"


def test_an_unrelated_percent_in_the_table_cannot_establish_a_numeric_unit():
    case, p = example()
    case["words"][1]["text"] = "Score"
    case["words"].append({"alias": "w4", "id": "unrelated", "text": "Failures %", "bbox_pdf_top_left": [100, 100, 150, 110]})
    column = p["blocks"][0]["columns"][0]
    column.update(unit="percent", unit_quote="%")
    result = resolve_metadata(case, reconstruct(case, matrix_proposal(p)))
    assert result["accepted"][0]["value"]["unit"] is None
    assert result["accepted"][0]["unit_issue"] == "unit_not_established_in_local_scope"


def test_thousand_counts_do_not_conflict_with_the_count_header():
    case, p = example()
    case["words"][1]["text"] = "# Trajectories"
    case["words"][3]["text"] = "49K"
    result = resolve_metadata(case, reconstruct(case, matrix_proposal(p)))
    assert result["accepted"][0]["value"]["unit"] == "thousand_count"
    assert result["accepted"][0]["unit_issue"] is None
