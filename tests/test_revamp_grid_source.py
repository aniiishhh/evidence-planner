import json
from copy import deepcopy

import pymupdf
import pytest

from evidence_planner.revamp.grid_source import PDFSpans, dense_grid
from evidence_planner.revamp.grid_tables import extract
from evidence_planner.revamp.source_adapter import sha


@pytest.fixture
def source(tmp_path):
    pdf_path = tmp_path / "source.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((30, 60), "Task", fontname="cour", fontsize=12)
    page.insert_text((100, 60), "AlphaBeta", fontname="cour", fontsize=12)
    for i in range(6):
        y = 80 + i * 20
        page.insert_text((30, y), f"item-{i}", fontname="cour", fontsize=12)
        page.insert_text((104, y), "0.50", fontname="cour", fontsize=12)
        page.insert_text((136, y), "1.00", fontname="cour", fontsize=12)
    pdf.save(pdf_path)
    pdf.close()
    with pymupdf.open(pdf_path) as pdf:
        words = [
            {"id": f"renamed:p1:w{i}", "text": w[4], "bbox_pdf_top_left": list(w[:4])}
            for i, w in enumerate(pdf[0].get_text("words"))
        ]

    def cell(word, row, column, span=1, header=False):
        b = word["bbox_pdf_top_left"]
        return {
            "bbox": dict(l=b[0], t=b[1], r=b[2], b=b[3], coord_origin="TOPLEFT"),
            "text": word["text"],
            "start_row_offset_idx": row,
            "end_row_offset_idx": row + 1,
            "start_col_offset_idx": column,
            "end_col_offset_idx": column + span,
            "column_header": header,
        }

    cells = [cell(words[0], 0, 0, header=True), cell(words[1], 0, 1, 2, True)]
    for i in range(6):
        cells.extend(cell(w, i + 1, j) for j, w in enumerate(words[2 + i * 3 : 5 + i * 3]))
    region = {
        "id": "renamed-table-0",
        "anchor_ids": ["anchor-a"],
        "raw_item": {"data": {"num_cols": 3, "num_rows": 7, "table_cells": cells}},
        "original_caption": "Comparative result matrix",
        "links": [],
        "overlap_region_ids": [],
    }
    pack = {
        "paper": {
            "paper_id": "renamed",
            "title": "Independent source fixture",
            "pdf_path": str(pdf_path),
            "pdf_sha256": sha(pdf_path),
            "document_path": "native",
            "document_sha256": "0" * 64,
        },
        "anchors": [{"id": "anchor-a", "page": 1, "bbox_pdf_top_left": [25, 45, 170, 190]}],
        "words_by_page": {"1": words},
        "text_items": [],
    }
    return pack, region


def test_glyph_spans_are_original_pdf_characters(source):
    pack, _ = source
    word = pack["words_by_page"]["1"][1]
    with PDFSpans(pack["paper"]["pdf_path"]) as spans:
        left = spans.word(word, 1, 0, 5)
        right = spans.word(word, 1, 5, 9)
        assert left["text"] == "Alpha" and right["text"] == "Beta"
        assert left["bbox_pdf_top_left"][2] <= right["bbox_pdf_top_left"][0] + 0.01
        with pytest.raises(ValueError):
            spans.word(word, 1, 0, 99)
    assert word["text"] == "AlphaBeta"


def test_native_grid_recovers_all_physical_columns(source):
    pack, region = source
    grid = dense_grid(pack, region)
    assert grid["num_columns"] == 3 and len(grid["rows"]) == 6
    assert all([c["text"] for c in row["cells"][1:]] == ["0.50", "1.00"] for row in grid["rows"])


def test_header_only_model_cannot_change_numerical_cells(source, tmp_path):
    pack, region = source
    metadata = {
        "columns": [
            {"column": 0, "parts": [{"word": "h0", "start": 0, "end": 4}], "role": "other"},
            {"column": 1, "parts": [{"word": "h1", "start": 0, "end": 5}], "role": "measurement"},
            {"column": 2, "parts": [{"word": "h1", "start": 5, "end": 9}], "role": "measurement"},
        ],
        "continuation": False,
        "unresolved": [],
    }

    class Provider:
        def __init__(self, **kw):
            pass

        def chat(self, messages, **kw):
            payload = json.loads(messages[1]["content"][0]["text"])
            assert "cells" not in payload and "values" not in payload
            return {"response": {"choices": [{"message": {"content": json.dumps(metadata)}}]}}

        def close(self):
            pass

    result, _, _, _ = extract(pack, region, tmp_path / "out", provider_factory=Provider)
    assert result["status"] == "source_checked_candidate"
    assert len(result["accepted"]) == 12
    assert {f["header"]["text"] for f in result["accepted"]} == {"Alpha", "Beta"}
    assert [f["value"]["raw_decimal"] for f in result["accepted"]].count("0.50") == 6
    assert len(result["header_character_sources"]) == 2


def test_numeric_continuation_first_row_is_not_lost(source):
    pack, region = deepcopy(source)
    region["raw_item"]["data"]["table_cells"] = region["raw_item"]["data"]["table_cells"][2:]
    for c in region["raw_item"]["data"]["table_cells"][:3]:
        c["column_header"] = True
    pack["anchors"][0]["bbox_pdf_top_left"][1] = 70
    grid = dense_grid(pack, region)
    assert grid["native_header_reclassified_as_data"]
    assert len(grid["rows"]) == 6
