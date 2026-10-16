import hashlib

import pymupdf
import pytest

from evidence_planner.pdf_tokens import (
    expand_aliases,
    extract_region_tokens,
    grounded_number,
    model_tokens,
    resolve_tokens,
    validate_pack,
)


def fixture_pdf(tmp_path, *, rotation=0, cropped=False):
    path = tmp_path / "source.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=400)
        page.insert_text((30, 50), "Model Success (%)")
        page.insert_text((30, 80), "Alpha 19.00")
        page.insert_text((30, 110), "Beta 0.76")
        page.insert_text((30, 200), "Outside 999")
        page.set_rotation(rotation)
        if cropped:
            page.set_cropbox(pymupdf.Rect(10, 10, 390, 390))
        doc.save(path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def region(rect=(20, 30, 250, 125)):
    return {"page": 1, "kind": "table", "index": 0, "transform": {"pdf_rect": rect}}


def test_grounding_retains_printed_precision_and_crop_independent_ids(tmp_path):
    path, sha = fixture_pdf(tmp_path)
    pack = extract_region_tokens(path, region(), expected_sha256=sha)
    again = extract_region_tokens(path, region(), expected_sha256=sha)
    assert pack == again
    wide = extract_region_tokens(path, region((0, 0, 400, 400)), expected_sha256=sha)
    assert {t["id"] for t in pack["tokens"]} < {t["id"] for t in wide["tokens"]}
    assert not any(t["text"] == "999" for t in pack["tokens"])
    tokens = {t["text"]: t for t in pack["tokens"]}
    assert grounded_number(pack, tokens["19.00"]["id"])["raw_value"] == "19.00"
    assert grounded_number(pack, tokens["19.00"]["id"])["printed_decimal_places"] == 2
    # A fractional-looking value supplies no implicit ratio or percentage unit.
    assert grounded_number(pack, tokens["0.76"]["id"])["explicit_unit"] is None
    with pytest.raises(ValueError, match="unambiguous"):
        grounded_number(pack, tokens["Alpha"]["id"])
    payload = model_tokens(pack)
    assert set(payload) == {"page", "region", "words"}
    ids = expand_aliases(pack, [payload["words"][0]["id"]])
    assert resolve_tokens(pack, ids)["text"] == payload["words"][0]["text"]
    for aliases in (["w999"], ["w0", "w0"], []):
        with pytest.raises(ValueError):
            expand_aliases(pack, aliases)
    with pytest.raises(ValueError, match="out-of-region"):
        resolve_tokens(pack, [next(t["id"] for t in wide["tokens"] if t["text"] == "999")])
    pack["tokens"][0]["text"] = "invented"
    with pytest.raises(ValueError, match="integrity"):
        validate_pack(pack)


def test_source_and_coordinate_mismatches_are_refused(tmp_path):
    path, sha = fixture_pdf(tmp_path)
    with pytest.raises(ValueError, match="hash"):
        extract_region_tokens(path, region(), expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="outside"):
        extract_region_tokens(path, region((-1, 0, 100, 100)), expected_sha256=sha)
    with pytest.raises(ValueError, match="finite"):
        extract_region_tokens(path, region((0, 0, float("nan"), 100)), expected_sha256=sha)
    with pytest.raises(ValueError, match="does not exist"):
        extract_region_tokens(path, dict(region(), page=2), expected_sha256=sha)
    for rotation, cropped in ((90, False), (0, True)):
        path, sha = fixture_pdf(tmp_path, rotation=rotation, cropped=cropped)
        with pytest.raises(ValueError, match="coordinate transform"):
            extract_region_tokens(path, region(), expected_sha256=sha)


def test_boundary_words_are_explicit_and_never_truncated(tmp_path):
    path, sha = fixture_pdf(tmp_path)
    full = extract_region_tokens(path, region(), expected_sha256=sha)
    alpha = next(t for t in full["tokens"] if t["text"] == "Alpha")
    left, top, right, bottom = alpha["bbox"]
    narrow = extract_region_tokens(
        path, region((left, top - 1, (left + right) / 2 - 1, bottom + 1)), expected_sha256=sha
    )
    assert not narrow["tokens"]
    assert [t["text"] for t in narrow["boundary_overlaps"]] == ["Alpha"]
    wider = extract_region_tokens(path, region((left, top - 1, right - 1, bottom + 1)), expected_sha256=sha)
    assert wider["tokens"][0]["text"] == "Alpha"
    assert wider["tokens"][0]["fully_inside_region"] is False
