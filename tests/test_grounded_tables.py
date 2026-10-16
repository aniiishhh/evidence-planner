import hashlib

import pymupdf
import pytest

from evidence_planner.grounded_tables import TokenTable, layout_schema, reconstruct_cells, reconstruct_table
from evidence_planner.pdf_tokens import extract_region_tokens


def table(tmp_path):
    path = tmp_path / "table.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=300)
        for x, y, text in (
            (20, 40, "Method"),
            (170, 40, "Success"),
            (270, 40, "Other"),
            (20, 70, "Alpha"),
            (170, 70, "19.00"),
            (270, 70, "20.0"),
            (20, 100, "Beta"),
            (170, 100, "0.76"),
            (270, 100, "0.96"),
            (20, 150, "Failure %"),
        ):
            page.insert_text((x, y), text)
        pdf.save(path)
    region = {"page": 1, "kind": "table", "index": 0, "transform": {"pdf_rect": [0, 0, 400, 200]}}
    pack = extract_region_tokens(path, region, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    aliases = {t["text"]: f"w{i}" for i, t in enumerate(pack["tokens"])}
    proposal = {
        "sections": [
            {
                "section_tokens": [aliases["Success"]],
                "unit_tokens": [],
                "metric": "success",
                "columns": [{"label_tokens": [aliases["Success"]]}, {"label_tokens": [aliases["Other"]]}],
                "rows": [
                    {
                        "label_tokens": [aliases["Alpha"]],
                        "fields": [],
                        "values": [aliases["19.00"], aliases["20.0"]],
                    },
                    {
                        "label_tokens": [aliases["Beta"]],
                        "fields": [],
                        "values": [aliases["0.76"], aliases["0.96"]],
                    },
                ],
            }
        ],
        "issues": [],
    }
    return pack, aliases, proposal


def test_values_and_unresolved_scale_are_recovered_from_actual_pdf(tmp_path):
    pack, aliases, proposal = table(tmp_path)
    result = reconstruct_table(pack, proposal)
    assert not result["rejected"]
    assert [x["raw_value"] for x in result["accepted"]] == ["19.00", "20.0", "0.76", "0.96"]
    assert result["unit_counts"] == {"unresolved_source_scale": 4}
    assert all(x["uncertainty_raw"] is None for x in result["accepted"])
    assert all(x["configuration_fields"] == [] for x in result["accepted"])
    # The API has no free-text replacement-value field.
    proposal["sections"][0]["rows"][0]["raw_value"] = "99.9"
    with pytest.raises(ValueError):
        TokenTable.model_validate(proposal)


def test_geometry_rejects_values_borrowed_from_other_rows_and_columns(tmp_path):
    pack, aliases, proposal = table(tmp_path)
    proposal["sections"][0]["rows"][0]["values"][0] = aliases["0.76"]
    result = reconstruct_table(pack, proposal)
    assert result["rejected"][0]["reason"] == "row_label_not_geometrically_aligned"
    pack, aliases, proposal = table(tmp_path)
    proposal["sections"][0]["rows"][0]["values"] = [aliases["20.0"], aliases["19.00"]]
    result = reconstruct_table(pack, proposal)
    assert [r["reason"] for r in result["rejected"]] == ["column_label_not_geometrically_aligned"] * 2
    proposal["sections"][0]["unit_tokens"] = [aliases["%"]]
    assert all(
        r["reason"] == "unit_evidence_below_value" for r in reconstruct_table(pack, proposal)["rejected"][2:]
    )


def test_refusals_and_missing_cells_remain_visible(tmp_path):
    pack, aliases, proposal = table(tmp_path)
    proposal["sections"][0]["rows"][0]["values"] = ["w999", None]
    result = reconstruct_table(pack, proposal)
    assert len(result["rejected"]) == 1 and len(result["empty_cells"]) == 1
    assert len(result["unassigned_numeric_token_ids"]) == 2
    proposal["sections"][0]["metric"] = "latency"
    result = reconstruct_table(pack, proposal)
    assert sum(r["reason"] == "metric_lacks_literal_source_anchor" for r in result["rejected"]) == 2
    proposal["sections"][0]["rows"][0]["values"] = []
    with pytest.raises(ValueError):
        reconstruct_table(pack, proposal)


def test_explicit_cell_header_links_preserve_rows_and_reject_reused_tokens(tmp_path):
    pack, aliases, legacy = table(tmp_path)
    section = legacy["sections"][0]
    cell_table = {
        "sections": [
            {
                "section_tokens": section["section_tokens"],
                "unit_tokens": [],
                "metric": "success",
                "rows": [
                    {
                        "label_tokens": row["label_tokens"],
                        "fields": [],
                        "cells": [
                            {"column_tokens": column["label_tokens"], "value_token": value}
                            for column, value in zip(section["columns"], row["values"], strict=True)
                        ],
                    }
                    for row in section["rows"]
                ],
            }
        ],
        "issues": [],
    }
    result = reconstruct_cells(pack, cell_table)
    assert not result["rejected"]
    assert [(c["layout_row"], c["raw_value"]) for c in result["accepted"]] == [
        (0, "19.00"),
        (0, "20.0"),
        (1, "0.76"),
        (1, "0.96"),
    ]
    cell_table["sections"][0]["rows"][1]["cells"][0]["value_token"] = aliases["19.00"]
    result = reconstruct_cells(pack, cell_table)
    assert result["rejected"][0]["reason"] == "repeated_numeric_source_token"
    assert len(result["accepted"]) == 3


def test_model_schema_only_allows_ids_present_in_the_source(tmp_path):
    pack, aliases, _ = table(tmp_path)
    schema = layout_schema(pack)
    cell = schema["$defs"]["TokenCell"]["properties"]
    assert set(cell["column_tokens"]["items"]["enum"]) == set(aliases.values())
    assert set(cell["value_token"]["enum"]) == set(aliases.values())


def test_metadata_and_overbroad_headers_are_not_measurements(tmp_path):
    pack, aliases, proposal = table(tmp_path)
    proposal["sections"][0]["columns"][0]["label_tokens"] = [aliases["Method"]]
    result = reconstruct_table(pack, proposal)
    assert sum(c["reason"] == "metadata_column_is_not_a_result_measurement" for c in result["rejected"]) == 2
    proposal["sections"][0]["columns"][0]["label_tokens"] = [
        aliases["Method"],
        aliases["Success"],
        aliases["Other"],
    ]
    result = reconstruct_table(pack, proposal)
    assert sum(c["reason"] == "header_spans_multiple_potential_columns" for c in result["rejected"]) == 2


def test_caption_units_do_not_leak_between_metrics_or_denominators(tmp_path):
    pack, _, proposal = table(tmp_path)
    result = reconstruct_table(pack, proposal, captions=["Success rate and tokens per step."])
    assert result["unit_counts"] == {"unresolved_source_scale": 4}
    proposal["sections"][0]["metric"] = "tokens"
    step = reconstruct_table(pack, proposal, captions=["Observation tokens per step."])
    action = reconstruct_table(pack, proposal, captions=["Observation tokens per action."])
    assert step["unit_counts"] == {"tokens_per_step": 4}
    assert action["unit_counts"] == {"tokens_per_action": 4}


def test_unknown_metric_uses_only_unambiguous_header_caption_context(tmp_path):
    pack, _, proposal = table(tmp_path)
    section = proposal["sections"][0]
    section["metric"] = "unknown"
    section["section_tokens"] = []
    section["columns"] = section["columns"][1:]
    for row in section["rows"]:
        row["values"] = row["values"][1:]
    result = reconstruct_table(pack, proposal, captions=["Average observation tokens per step."])
    assert result["metric_counts"] == {"tokens": 2}
    assert result["unit_counts"] == {"tokens_per_step": 2}
    assert all(c["metric_basis"] == "unique_literal_header_caption_metric" for c in result["accepted"])
    ambiguous = reconstruct_table(pack, proposal, captions=["Success rate and tokens per step."])
    assert ambiguous["metric_counts"] == {"unknown": 2}
    assert ambiguous["unit_counts"] == {"unresolved_source_scale": 2}
