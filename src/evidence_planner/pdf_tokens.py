"""Immutable PDF-word grounding for damaged table grids.

The source PDF supplies every string and number. Models may select token IDs;
they cannot supply replacement values. Geometry is evidence, not proof that a
model attached a value to the right method or metric.
"""

import hashlib
import importlib.metadata
import math
from pathlib import Path

import pymupdf

from .ingestion import numeric_candidate
from .storage import dumps

TOKEN_PROTOCOL = "pdf-word-grounding-v1"


def digest(value):
    return hashlib.sha256(dumps(value)).hexdigest()


def _rect(value):
    if len(value) != 4 or any(not math.isfinite(x) for x in value):
        raise ValueError("Expected four finite rectangle coordinates")
    rect = pymupdf.Rect(value)
    if rect.is_empty or rect.is_infinite:
        raise ValueError("Empty or infinite source rectangle")
    return rect


def extract_region_tokens(pdf, region, *, expected_sha256):
    """Select whole words by center from a previously recorded unrotated crop.

    Extract the full page before filtering so IDs do not depend on crop size.
    Keep partially overlapping words separately: silently clipping or assigning
    them to a neighboring table could lose signs, units, or source provenance.
    Rotated/non-default crop boxes follow ingestion.py's explicit refusal.
    """
    pdf = Path(pdf)
    source_sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if source_sha != expected_sha256:
        raise ValueError("Source PDF hash mismatch")
    page_number = region["page"]
    if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
        raise ValueError("Source page numbers are positive integers")
    region_rect = _rect(region["transform"]["pdf_rect"])
    version = importlib.metadata.version("pymupdf")
    with pymupdf.open(pdf) as document:
        if page_number > len(document):
            raise ValueError("Source page does not exist")
        page = document[page_number - 1]
        if page.rotation or page.cropbox != page.mediabox:
            raise ValueError("Rotated or cropped source pages require an explicit coordinate transform")
        if region_rect not in page.rect:
            raise ValueError("Source region extends outside the page")
        raw_words = page.get_text("words", sort=False, flags=pymupdf.TEXTFLAGS_WORDS)
        tokens, boundary = [], []
        for ordinal, word in enumerate(raw_words):
            word_rect = _rect(word[:4])
            overlap = word_rect & region_rect
            if overlap.is_empty:
                continue
            center = pymupdf.Point((word[0] + word[2]) / 2, (word[1] + word[3]) / 2)
            token = {
                "id": f"{source_sha}:p{page_number}:w{ordinal}",
                "page_word_ordinal": ordinal,
                "bbox": list(word_rect),
                "text": word[4],
                "block": word[5],
                "line": word[6],
                "word": word[7],
                "fully_inside_region": word_rect in region_rect,
            }
            (tokens if center in region_rect else boundary).append(token)
        page_rect = list(page.rect)
    record = {
        "protocol": TOKEN_PROTOCOL,
        "pdf_sha256": source_sha,
        "pymupdf_version": version,
        "extraction": {"sort": False, "flags": pymupdf.TEXTFLAGS_WORDS, "selection": "word_center"},
        "page": page_number,
        "page_rect": page_rect,
        "pdf_rect": list(region_rect),
        "region_identity": {"kind": region["kind"], "index": region["index"]},
        "tokens": tokens,
        "boundary_overlaps": boundary,
        "qualification": "Original PDF words and positions, not validated table roles or answer labels. OCR-only content needs a separately declared extraction path.",
    }
    return dict(record, sha256=digest(record))


def validate_pack(pack):
    if pack.get("protocol") != TOKEN_PROTOCOL or pack.get("sha256") != digest(
        {k: v for k, v in pack.items() if k != "sha256"}
    ):
        raise ValueError("PDF token pack integrity mismatch")
    tokens = {t["id"]: t for t in pack["tokens"]}
    if len(tokens) != len(pack["tokens"]):
        raise ValueError("Repeated source token IDs")
    return tokens


def resolve_tokens(pack, ids):
    """Return selected source words in geometric reading order, never model text."""
    tokens = validate_pack(pack)
    if not ids or len(set(ids)) != len(ids) or any(i not in tokens for i in ids):
        raise ValueError("Empty, repeated, or out-of-region token selection")
    selected = sorted((tokens[i] for i in ids), key=lambda t: (t["bbox"][1], t["bbox"][0], t["id"]))
    return {"text": " ".join(t["text"] for t in selected), "tokens": selected}


def grounded_number(pack, token_id):
    token = resolve_tokens(pack, [token_id])["tokens"][0]
    candidate = numeric_candidate(token["text"])
    if candidate is None:
        raise ValueError("Selected PDF word is not an unambiguous printed number")
    return {**candidate, "source_token_id": token_id, "source_text": token["text"], "bbox": token["bbox"]}


def model_tokens(pack):
    """Opaque local aliases keep prompts small; answers/scoring metadata absent."""
    validate_pack(pack)
    return {
        "page": pack["page"],
        "region": pack["pdf_rect"],
        "words": [
            {"id": f"w{i}", "text": t["text"], "bbox": [round(x, 2) for x in t["bbox"]]}
            for i, t in enumerate(pack["tokens"])
        ],
    }


def expand_aliases(pack, aliases):
    validate_pack(pack)
    index = {f"w{i}": t["id"] for i, t in enumerate(pack["tokens"])}
    if not aliases or len(set(aliases)) != len(aliases) or any(i not in index for i in aliases):
        raise ValueError("Unknown, repeated or empty PDF token aliases")
    return [index[i] for i in aliases]
