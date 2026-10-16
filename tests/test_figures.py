import json

import pytest

from evidence_planner.figures import FigureDescription, caption_candidates, describe_figure, inventory


def test_inventory_keeps_unknown_pictures_and_figure_like_table_misclassifications(tmp_path):
    crop = tmp_path / "figure.png"
    crop.write_bytes(b"test-only-image")
    document = {
        "texts": [{"text": "Figure 2: Performance curve"}],
        "pictures": [{"captions": []}],
        "tables": [{"captions": [{"$ref": "#/texts/0"}]}],
    }
    (tmp_path / "document.json").write_text(json.dumps(document))
    (tmp_path / "regions.json").write_text(
        json.dumps([{"kind": "table", "index": 0, "crop": str(crop), "page": 1}])
    )
    records = inventory(
        [{"status": "complete", "output": str(tmp_path), "paper_id": "p", "runid": "run"}],
        {"p": {"paper_id": "p", "split": "evaluation", "pdf_path": "test.pdf", "sha256": "pdf"}},
    )
    assert len(records) == 2
    assert records[0]["caption_candidates"] == ["unknown"]
    assert records[0]["status"] == "missing_crop"
    assert records[1]["detection_kind"] == "table"
    assert "chart" in records[1]["caption_candidates"]
    assert "diagram" in caption_candidates("Overview of the architecture")


def test_figure_description_refuses_modified_source_crop_before_model_call(tmp_path):
    source = tmp_path / "figure.png"
    source.write_bytes(b"modified")
    record = {"regions": [{"crop": str(source), "image_sha256": "not-this-image"}]}
    with pytest.raises(ValueError, match="changed"):
        describe_figure(record, object())
    with pytest.raises(ValueError):
        FigureDescription.model_validate({"kind": "simple_line", "numeric_answer": 100})
