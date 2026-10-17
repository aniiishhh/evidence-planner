"""Focused gates: provenance, axis association, digitization and bounded failure handling."""

from copy import deepcopy

import pytest

from evidence_planner.revamp.figure_extraction import (
    calibrate,
    estimated_value,
    ocr_words,
    point_has_curve_pixels,
    reconstruct,
    reconstruct_points,
    run_bounded,
    tick_number,
)


def response(value):
    import json
    return {"response": {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]}}


@pytest.fixture
def case(tmp_path):
    from evidence_planner.revamp.source_adapter import sha
    image = tmp_path / "source.png"
    image.write_bytes(b"image")
    words = []
    for i, (text, b) in enumerate([("Steps", [.4,.9,.5,.95]), ("Reward", [0,.3,.04,.5]),
                                   ("Grounding", [.5,.6,.65,.65]), ("0", [.02,.8,.04,.82]),
                                   ("1", [.02,.2,.04,.22]), ("0.75", [.4,.34,.48,.38]),
                                   ("200", [.7,.85,.76,.9])]):
        words.append({"id": f"pdf:p1:w{i}", "alias": f"w{i}", "text": text, "source_kind": "pdf_text",
                      "bbox_normalized": b, "bbox_pdf_top_left": [x*100 for x in b]})
    return {"region_id": "paper-picture-1", "paper_id": "paper", "paper": {"title": "Example"},
            "words": words, "source_anchor": {"id": "a1"}, "image_path": str(image), "image_sha256": sha(image),
            "context": [{"id": "c0", "source_ref": "#/texts/1", "text": "A shows reward versus steps.",
                         "relation": "caption", "ambiguous": False}], "ocr": {"status": "not_needed"},
            "overlap_region_ids": []}


@pytest.fixture
def proposal():
    def lab(tokens):
        return {"label_tokens": tokens, "label_text": "unused text"}
    return {"kind": "chart", "panels": [{"id": "p0", **lab([]), "chart_type": "line",
            "bbox": [.1,.1,.9,.85], "error_bars": "absent"}],
            "axes": [{"id": "x0", "panel_id": "p0", **lab(["w0"]), "side": "x", "scale": "linear", "tick_tokens": []},
                     {"id": "y0", "panel_id": "p0", **lab(["w1"]), "side": "left", "scale": "linear",
                      "tick_tokens": [["w3"], ["w4"]]}],
            "series": [{"id": "s0", "panel_id": "p0", **lab(["w2"]), "x_axis_id": "x0", "y_axis_id": "y0",
                        "color": "teal", "line_style": "solid", "marker": "circle"}],
            "nodes": [], "edges": [], "observations": ["UNVERIFIED BEST METHOD"], "limitations": []}


def test_source_text_excludes_generated_narrative(case, proposal):
    r = reconstruct(case, response(proposal))
    assert "A shows reward" in r["search_description"]
    assert "Grounding" in r["search_description"]
    assert "UNVERIFIED" not in r["search_description"]
    assert r["unchecked_notes"] == ["UNVERIFIED BEST METHOD"]
    assert r["series"][0]["association_status"].startswith("visual_candidate")


@pytest.mark.parametrize("change", ["word", "panel", "axis", "duplicate", "bbox"])
def test_invalid_links_rejected(case, proposal, change):
    if change == "word":
        proposal["series"][0]["label_tokens"] = ["w999"]
    elif change == "panel":
        proposal["axes"][0]["panel_id"] = "p999"
    elif change == "axis":
        proposal["series"][0]["y_axis_id"] = "x0"
        r = reconstruct(case, response(proposal))
        assert r["status"] == "partial_structure" and not r["series"] and r["unresolved_series"]
        return
    elif change == "duplicate":
        proposal["axes"].append(deepcopy(proposal["axes"][0]))
    else:
        proposal["panels"][0]["bbox"] = [.5,0,.3,1]
    with pytest.raises(ValueError):
        reconstruct(case, response(proposal))


def test_ocr_does_not_become_native_pdf_or_search_text(case, proposal):
    case["words"][2].update(source_kind="ocr", confidence=95)
    r = reconstruct(case, response(proposal))
    assert r["series"][0]["label_status"] == "ocr_grounded_pending_review"
    assert "Grounding" not in r["search_description"]


def test_small_panel_overflow_clipped_with_original_retained(case, proposal):
    proposal["panels"][0]["bbox"] = [0, -.02, 1, 1]
    p = reconstruct(case, response(proposal))["panels"][0]
    assert p["bbox"] == [0, 0, 1, 1] and p["raw_bbox"] == [0, -.02, 1, 1]
    proposal["panels"][0]["bbox"] = [0, -.3, 1, 1]
    with pytest.raises(ValueError):
        reconstruct(case, response(proposal))


def test_linear_digitization_and_tolerance(case, proposal):
    axis = reconstruct(case, response(proposal))["axes"][1]
    v = estimated_value(axis, .36)
    assert v["value"] == pytest.approx(.75)
    assert v["absolute_tolerance"] >= .02
    assert v["kind"] == "approximate"
    with pytest.raises(ValueError):
        estimated_value(axis, 0)


def test_log_digitization_and_flattened_superscript():
    assert tick_number("10²", "log") == 100
    assert tick_number("10^3", "log") == 1000
    assert tick_number("103", "log") == 103
    assert tick_number("103", "linear") == 103
    axis = {"scale": "log", "side": "left", "ticks": [
        {"text": "1", "kinds": ["pdf_text"], "bbox_normalized": [0,.79,.02,.81]},
        {"text": "100", "kinds": ["pdf_text"], "bbox_normalized": [0,.19,.02,.21]}]}
    assert estimated_value(axis, .5)["value"] == pytest.approx(10)
    axis["ticks"][1]["kinds"] = ["ocr"]
    with pytest.raises(ValueError):
        calibrate(axis)


def test_inconsistent_ticks_rejected(case, proposal):
    axis = reconstruct(case, response(proposal))["axes"][1]
    axis["ticks"].append({"text": "0.9", "kinds": ["pdf_text"], "bbox_normalized": [0,.49,.02,.51]})
    with pytest.raises(ValueError):
        calibrate(axis)


def point(tokens):
    return {"series_id": "s0", "value_tokens": tokens, "category_tokens": [], "category_text": "",
            "x_tokens": ["w6"], "y_position": None}


def test_printed_points_reconstruct_and_deduplicate(case, proposal):
    m = reconstruct(case, response(proposal))
    result = reconstruct_points(case, m, response({"points": [point(["w5"]), point(["w5"]), point(["w4"])], "limitations": []}))
    assert len(result["points"]) == 1
    assert result["points"][0]["value"]["raw_decimal"] == "0.75"
    assert len(result["unresolved_points"]) == 2


def test_ocr_number_remains_quarantined_even_at_high_confidence(case, proposal):
    case["words"][5].update(source_kind="ocr", confidence=99)
    r = reconstruct_points(case, reconstruct(case, response(proposal)), response({"points": [point(["w5"])], "limitations": []}))
    assert not r["points"]
    assert r["quarantined_ocr_points"][0]["value"]["raw_decimal"] == "0.75"
    assert r["quarantined_ocr_points"][0]["execution_readiness"].startswith("quarantined")


def test_missing_identity_not_accepted(case, proposal):
    p = point(["w5"])
    p["x_tokens"] = []
    r = reconstruct_points(case, reconstruct(case, response(proposal)), response({"points": [p], "limitations": []}))
    assert not r["points"]


def test_approximate_point_needs_matching_image_pixels(case, proposal):
    import pymupdf
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
    pix.clear_with(255)
    for x in range(71, 76):
        pix.set_pixel(x, 36, (0, 100, 100))
    pix.save(case["image_path"])
    m = reconstruct(case, response(proposal))
    p = point([])
    p["y_position"] = .36
    r = reconstruct_points(case, m, response({"points": [p], "limitations": []}))
    assert len(r["points"]) == 1 and r["points"][0]["value"]["value"] == pytest.approx(.75)
    assert not point_has_curve_pixels(case, m["series"][0], r["points"][0]["x_source"], .2)
    p["y_position"] = .2
    r = reconstruct_points(case, m, response({"points": [p], "limitations": []}))
    assert not r["points"] and "quarantined" in r["unresolved_points"][0]["reason"]


def test_diagram_quote_is_not_semantic_verification(case, proposal):
    proposal["nodes"] = [{"id": "a", "label_tokens": ["w0"], "label_text": ""},
                          {"id": "b", "label_tokens": ["w1"], "label_text": ""}]
    proposal["edges"] = [{"from_node": "a", "to_node": "b", "support_context_id": "c0",
                          "support_quote": "A shows reward"}]
    r = reconstruct(case, response(proposal))
    assert r["edges"][0]["quote_status"] == "literal_source_quote"
    assert r["edges"][0]["relation_status"] == "candidate_semantic_support_pending"


def test_automatic_retry_and_quarantine(case, proposal):
    calls = []
    def send(payload):
        calls.append(payload)
        return response({}) if len(calls) == 1 else response(proposal)
    result = run_bounded(case, send)
    assert len(calls) == 2 and result["status"] == "structured_candidate"
    assert "automatic_validation_feedback" in calls[1]["messages"][1]["content"][0]["text"]
    calls.clear()
    def fail(payload):
        calls.append(payload)
        return response({})
    assert run_bounded(case, fail)["status"] == "quarantined"
    assert len(calls) == 2


def test_truncated_response_rejected(case, proposal):
    raw = response(proposal)
    raw["response"]["choices"][0]["finish_reason"] = "length"
    with pytest.raises(ValueError):
        reconstruct(case, raw)


@pytest.mark.parametrize("missing", [True, False])
def test_ocr_unavailable_or_failed_is_explicit(monkeypatch, missing):
    import subprocess
    monkeypatch.setattr("evidence_planner.revamp.figure_extraction.shutil.which", lambda _: None if missing else "tesseract")
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["tesseract"])
    monkeypatch.setattr("evidence_planner.revamp.figure_extraction.subprocess.run", fail)
    words, status = ocr_words("unused.png")
    assert words == []
    assert status["status"] == ("unavailable" if missing else "failed")
