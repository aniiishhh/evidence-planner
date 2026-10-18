from copy import deepcopy

import pymupdf
import pytest

from evidence_planner.revamp.bar_relations import Layout, derive, native_rectangles


def fixture():
    texts = [("title", "Fictional benchmark", [30, 8, 70, 16]),
             ("t0", "0", [5, 96, 15, 104]), ("t1", "100", [5, 16, 15, 24]),
             ("a", "Category-A", [35, 104, 45, 112]), ("b", "Category-B", [75, 104, 85, 112]),
             ("left", "Cedar", [130, 9, 155, 17]), ("right", "Maple", [130, 29, 155, 37])]
    words = {key: {"id": "source:" + key, "text": text, "bbox_pdf_top_left": box} for key, text, box in texts}
    rectangles = {"legend-a": {"id": "legend-a", "bbox": [120, 10, 128, 16], "fill": [0.1, 0.4, 0.7]},
                  "legend-b": {"id": "legend-b", "bbox": [120, 30, 128, 36], "fill": [0.2, 0.7, 0.3]}}
    for key, box, legend in [("a1", [33, 60, 39, 100], "legend-a"), ("a2", [41, 40, 47, 100], "legend-b"),
                             ("b1", [73, 60, 79, 100], "legend-a"), ("b2", [81, 60.2, 87, 100], "legend-b")]:
        rectangles[key] = {"id": key, "bbox": box, "fill": rectangles[legend]["fill"]}
    layout = Layout.model_validate({"panels": [{"title_words": ["title"], "tick_words": ["t0", "t1"],
                                                "categories": [{"words": ["a"], "rotated": False}, {"words": ["b"], "rotated": False}]}],
                                    "series": [{"label_words": ["left"], "legend_rectangle": "legend-a"},
                                               {"label_words": ["right"], "legend_rectangle": "legend-b"}]})
    return {"words": words, "rectangles": rectangles}, layout


def test_native_heights_determine_relationship_without_numerical_vlm_values():
    case, layout = fixture()
    case["words"]["t0"]["bbox_pdf_top_left"] = [11, 96, 15, 104]
    case["words"]["t1"]["bbox_pdf_top_left"] = [1, 16, 15, 24]
    result = derive(case, layout)
    assert [r["relation"] for r in result["relations"]] == ["lower", "indistinguishable"]
    assert result["assigned_bar_count"] == 4
    assert not any("value" in r for r in result["relations"])
    assert result["relations"][0]["left_series"]["text"] == "Cedar"


def test_four_line_rectangle_export_is_recognized_but_skewed_path_is_not():
    a, b, c, d = [pymupdf.Point(*xy) for xy in [(0, 0), (4, 0), (4, 3), (0, 3)]]
    drawing = {"rect": pymupdf.Rect(0, 0, 4, 3), "items": [("l", a, b), ("l", b, c), ("l", c, d), ("l", d, a)]}
    assert list(native_rectangles(drawing)) == [("polygon", drawing["rect"])]
    drawing["items"][0] = ("l", a, pymupdf.Point(4, 1))
    assert list(native_rectangles(drawing)) == []


def test_missing_bar_is_not_zero_or_negative_result():
    case, layout = fixture()
    del case["rectangles"]["b2"]
    result = derive(case, layout)
    assert len(result["relations"]) == 1
    assert result["coverage"][1]["missing_series"] == ["Maple"]


@pytest.mark.parametrize("change", ["wrong_legend", "duplicate_bar", "nonzero_axis", "wrong_category"])
def test_unsupported_or_misattributed_geometry_refuses(change):
    case, layout = fixture()
    if change == "wrong_legend":
        layout.series[0].legend_rectangle = "legend-b"
    elif change == "duplicate_bar":
        case["rectangles"]["duplicate"] = deepcopy(case["rectangles"]["a1"])
        case["rectangles"]["duplicate"]["id"] = "duplicate"
    elif change == "nonzero_axis":
        case["words"]["t0"]["text"] = "10"
    else:
        case["words"]["a"]["bbox_pdf_top_left"] = [35, 10, 45, 20]
    with pytest.raises(ValueError):
        derive(case, layout)
