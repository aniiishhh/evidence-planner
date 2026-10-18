"""Bind native Docling cells to PDF words/characters before semantic interpretation.

Docling values are search hints only. Emitted text always comes from the original PDF.
"""

import re
from copy import deepcopy
from statistics import median

import pymupdf


def canonical(text):
    return re.sub(r"\s+", "", text).replace("−", "-").replace("–", "-")


def bounds(cell):
    b = cell["bbox"]
    if b["coord_origin"] != "TOPLEFT":
        raise ValueError("Native cell bounds must be in top-left PDF coordinates")
    return [b["l"], b["t"], b["r"], b["b"]]


def inside(rect, box, margin=0):
    x, y = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin


def intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


class PDFSpans:
    def __init__(self, pdf_path):
        self.pdf = pymupdf.open(pdf_path)
        self.characters = {}

    def close(self):
        self.pdf.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def page(self, page):
        if page not in self.characters:
            raw = self.pdf[page - 1].get_text("rawdict")
            self.characters[page] = [
                char
                for block in raw["blocks"]
                if block.get("type") == 0
                for line in block["lines"]
                for span in line["spans"]
                for char in span["chars"]
                if char["c"].strip()
            ]
        return self.characters[page]

    def word(self, word, page, start, end):
        if not 0 <= start < end <= len(word["text"]):
            raise ValueError("Invalid source character span")
        if start == 0 and end == len(word["text"]):
            return word
        chars = [c for c in self.page(page) if inside(c["bbox"], word["bbox_pdf_top_left"], 0.01)]
        if "".join(c["c"] for c in chars) != word["text"]:
            raise ValueError("PDF glyphs do not uniquely reconstruct this source word")
        # Index by source characters, not bytes or guessed token boundaries.
        selected = chars[start:end]
        if len(selected) != end - start:
            raise ValueError("Source glyph/character indexing mismatch")
        rect = [
            min(c["bbox"][0] for c in selected),
            min(c["bbox"][1] for c in selected),
            max(c["bbox"][2] for c in selected),
            max(c["bbox"][3] for c in selected),
        ]
        return {
            **word,
            "id": word["id"] + f":chars:{start}:{end}",
            "text": word["text"][start:end],
            "bbox_pdf_top_left": rect,
            "character_source": {"word_id": word["id"], "start": start, "end": end, "page": page},
        }


def bind_cell(cell, words, page, spans):
    rect = bounds(cell)
    target = canonical(cell.get("text", ""))
    if not target:
        return [], "native_blank"
    nearby = [w for w in words if inside(w["bbox_pdf_top_left"], rect, 1.5)]
    nearby.sort(key=lambda w: (round(w["bbox_pdf_top_left"][1] / 2), w["bbox_pdf_top_left"][0]))
    # A strict exact-source match; no numeric correction from Docling/OCR text.
    matches = []
    for start in range(len(nearby)):
        for end in range(start + 1, min(len(nearby), start + 16) + 1):
            part = nearby[start:end]
            if canonical(" ".join(w["text"] for w in part)) == target:
                matches.append(part)
    identities = {tuple(w["id"] for w in part): part for part in matches}
    if len(identities) == 1:
        return next(iter(identities.values())), "pdf_words_exact"
    if len(identities) > 1:
        return [], "ambiguous_source_match"
    # Native PDF sometimes fuses neighboring cells into one word. Split only at
    # an exact target substring whose ORIGINAL glyphs land inside this cell.
    parts = []
    for word in words:
        if not intersects(word["bbox_pdf_top_left"], rect):
            continue
        text = canonical(word["text"])
        if len(text) != len(word["text"]):
            continue
        for match in re.finditer(re.escape(target), text):
            try:
                part = spans.word(word, page, match.start(), match.end())
            except ValueError:
                continue
            if inside(part["bbox_pdf_top_left"], rect, 2):
                parts.append(part)
    unique = {w["id"]: w for w in parts}
    if len(unique) == 1:
        return [next(iter(unique.values()))], "pdf_character_span_exact"
    return [], "unbound_native_cell"


def extract_grid(pack, region):
    table = region["raw_item"].get("data", {})
    anchor = next(a for a in pack["anchors"] if a["id"] == region["anchor_ids"][0])
    page = anchor["page"]
    words = [
        w
        for w in pack["words_by_page"][str(page)]
        if intersects(w["bbox_pdf_top_left"], anchor["bbox_pdf_top_left"])
    ]
    records = []
    derived = {}
    with PDFSpans(pack["paper"]["pdf_path"]) as spans:
        for i, cell in enumerate(table.get("table_cells", [])):
            if not cell.get("bbox"):
                continue
            selected, status = bind_cell(cell, words, page, spans)
            for w in selected:
                if w.get("character_source"):
                    derived[w["id"]] = w
            records.append(
                {
                    "id": f"g{i}",
                    "row": cell["start_row_offset_idx"],
                    "end_row": cell["end_row_offset_idx"],
                    "column": cell["start_col_offset_idx"],
                    "end_column": cell["end_col_offset_idx"],
                    "column_header": cell["column_header"],
                    "row_section": cell.get("row_section", False),
                    "native_text": cell.get("text", ""),
                    "text": " ".join(w["text"] for w in selected),
                    "word_ids": [w["id"] for w in selected],
                    "bbox": bounds(cell),
                    "status": status,
                }
            )
    header_end = max((r["end_row"] for r in records if r["column_header"]), default=0)
    data = [r for r in records if r["row"] >= header_end and not r["row_section"]]
    column_centers = {
        c: median(
            (r["bbox"][0] + r["bbox"][2]) / 2 for r in data if r["column"] == c and r["end_column"] == c + 1
        )
        for c in range(table.get("num_cols", 0))
        if any(r["column"] == c and r["end_column"] == c + 1 for r in data)
    }
    return {
        "region_id": region["id"],
        "paper_id": pack["paper"]["paper_id"],
        "page": page,
        "num_rows": table.get("num_rows", 0),
        "num_columns": table.get("num_cols", 0),
        "header_end_row": header_end,
        "column_centers": column_centers,
        "cells": records,
        "derived_words": list(derived.values()),
        "coverage": {
            "cells": len(records),
            "nonempty": sum(bool(r["native_text"].strip()) for r in records),
            "source_bound": sum(bool(r["word_ids"]) for r in records),
            "unbound_nonempty": sum(bool(r["native_text"].strip()) and not r["word_ids"] for r in records),
        },
    }


def with_derived_words(pack, words):
    updated = deepcopy(pack)
    for word in words:
        page = str(word["character_source"]["page"])
        known = {w["id"] for w in updated["words_by_page"][page]}
        if word["id"] not in known:
            updated["words_by_page"][page].append(word)
    return updated


def clusters(items, coordinate, tolerance):
    result = []
    for item in sorted(items, key=coordinate):
        if result and abs(coordinate(item) - median(coordinate(i) for i in result[-1])) <= tolerance:
            result[-1].append(item)
        else:
            result.append([item])
    return result


def dense_grid(pack, region):
    """Strict specialization for dense native numerical matrices with one label column.

    Reject topology disagreements instead of using Docling's sometimes merged values.
    Other tables remain on their existing extraction path.
    """
    from evidence_planner.revamp.table_extraction import parse_printed

    table = region["raw_item"]["data"]
    anchor = next(a for a in pack["anchors"] if a["id"] == region["anchor_ids"][0])
    header_cells = [c for c in table["table_cells"] if c.get("column_header") and c.get("bbox")]
    # Docling may label a continuation's first DATA row as a header. Preserve it
    # when it is predominantly numerical and has no literal identifying header.
    header_reclassified = False
    if header_cells:
        names = {
            "task",
            "method",
            "model",
            "agent",
            "system",
            "setting",
            "dataset",
            "metric",
            "approach",
            "benchmark",
        }
        first = min(header_cells, key=lambda c: c["start_col_offset_idx"])
        numeric = sum(parse_printed(c.get("text", "")) is not None for c in header_cells)
        if numeric >= len(header_cells) * 0.5 and first.get("text", "").strip().casefold() not in names:
            header_cells = []
            header_reclassified = True
    body_start = max((bounds(c)[3] for c in header_cells), default=anchor["bbox_pdf_top_left"][1]) + 0.2
    words = [
        w
        for w in pack["words_by_page"][str(anchor["page"])]
        if inside(w["bbox_pdf_top_left"], anchor["bbox_pdf_top_left"])
    ]
    body = [w for w in words if (w["bbox_pdf_top_left"][1] + w["bbox_pdf_top_left"][3]) / 2 > body_start]
    quantity = [w for w in body if parse_printed(w["text"]) is not None]
    if len(quantity) < 12:
        raise ValueError("Not a dense native numerical matrix")

    def x(w):
        return (w["bbox_pdf_top_left"][0] + w["bbox_pdf_top_left"][2]) / 2

    def y(w):
        return (w["bbox_pdf_top_left"][1] + w["bbox_pdf_top_left"][3]) / 2

    columns = clusters(quantity, x, 3)
    support = max(len(c) for c in columns)
    columns = [c for c in columns if len(c) >= max(3, support * 0.8)]
    if len(columns) < 2 or len(columns) + 1 != table["num_cols"]:
        raise ValueError("Native numerical columns disagree with grid topology")
    centers = [median(x(w) for w in c) for c in columns]
    selected = {w["id"] for c in columns for w in c}
    bands = clusters([w for w in quantity if w["id"] in selected], y, 1.8)
    if any(len(band) != len(columns) for band in bands):
        raise ValueError("Some native rows have missing or extra numerical cells")
    rows = []
    label_words = set()
    for index, band in enumerate(bands):
        cy = median(y(w) for w in band)
        ordered = sorted(band, key=x)
        if any(abs(x(w) - centers[j]) > 3 for j, w in enumerate(ordered)):
            raise ValueError("Numerical row does not align with source columns")
        labels = [w for w in body if x(w) < centers[0] - 12 and abs(y(w) - cy) <= 2]
        labels.sort(key=lambda w: w["bbox_pdf_top_left"][0])
        if not labels or label_words.intersection(w["id"] for w in labels):
            raise ValueError("Dense source rows need distinct source labels")
        label_words.update(w["id"] for w in labels)
        cells = []
        for column, parts in enumerate([labels, *[[w] for w in ordered]]):
            boxes = [w["bbox_pdf_top_left"] for w in parts]
            cells.append(
                {
                    "column": column,
                    "text": " ".join(w["text"] for w in parts),
                    "word_ids": [w["id"] for w in parts],
                    "bbox": [
                        min(b[0] for b in boxes),
                        min(b[1] for b in boxes),
                        max(b[2] for b in boxes),
                        max(b[3] for b in boxes),
                    ],
                }
            )
        rows.append({"row": index, "cells": cells})
    return {
        "region_id": region["id"],
        "paper_id": pack["paper"]["paper_id"],
        "page": anchor["page"],
        "num_columns": len(columns) + 1,
        "rows": rows,
        "column_centers": [
            median((r["cells"][0]["bbox"][0] + r["cells"][0]["bbox"][2]) / 2 for r in rows),
            *centers,
        ],
        "header_words": [w for w in words if y(w) <= body_start],
        "body_start": body_start,
        "native_header_reclassified_as_data": header_reclassified,
        "source_word_count": sum(len(c["word_ids"]) for r in rows for c in r["cells"]),
        "protocol": "native-dense-grid-v1",
    }
