"""Recover ruled numeric table grids from immutable PDF words, without inference.

This is a structural fallback, not a source-truth oracle. It preserves empty
cells and ambiguous metadata rather than filling from neighboring rows.
"""

import hashlib
import math
from collections import defaultdict
from statistics import median

import pymupdf

from .corpus_linking import measurement
from .pdf_tokens import digest, validate_pack

GRID_PROTOCOL = "pdf-ruled-word-grid-v1"


def center(token, axis):
    return (token["bbox"][axis] + token["bbox"][axis + 2]) / 2


def selection(tokens):
    tokens = sorted(tokens, key=lambda t: t["page_word_ordinal"])
    return {"text": " ".join(t["text"] for t in tokens), "token_ids": [t["id"] for t in tokens]}


def horizontal_rules(pdf, pack):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != pack["pdf_sha256"]:
        raise ValueError("Source PDF hash mismatch")
    rect = pymupdf.Rect(pack["pdf_rect"])
    candidates = []
    with pymupdf.open(pdf) as document:
        page = document[pack["page"] - 1]
        if page.rotation or page.cropbox != page.mediabox:
            raise ValueError("Unsupported page coordinate transform")
        for drawing in page.get_drawings():
            segments = []
            for item in drawing["items"]:
                if item[0] == "l":
                    segments.append((item[1], item[2]))
                elif item[0] == "re":
                    box = item[1]
                    segments.extend([(box.top_left, box.top_right), (box.bottom_left, box.bottom_right)])
            for start, end in segments:
                overlap = min(max(start.x, end.x), rect.x1) - max(min(start.x, end.x), rect.x0)
                if (
                    abs(start.y - end.y) < 0.2
                    and overlap >= 0.7 * rect.width
                    and rect.y0 - 5 <= start.y <= rect.y1 + 5
                ):
                    candidates.append(start.y)
    # Double rules are a single block boundary, never an extra data row.
    groups = []
    for y in sorted(candidates):
        if groups and y - groups[-1][-1] <= 2.2:
            groups[-1].append(y)
        else:
            groups.append([y])
    return [median(group) for group in groups]


def same_row(left, right):
    overlap = min(left[3], right[3]) - max(left[1], right[1])
    return overlap >= 0.35 * min(left[3] - left[1], right[3] - right[1])


def _numeric_rows(tokens):
    rows = []
    for token in sorted(tokens, key=lambda t: (center(t, 1), center(t, 0))):
        if measurement(token["text"]) is None:
            continue
        matches = [r for r in rows if same_row(r[0]["bbox"], token["bbox"])]
        if len(matches) > 1:
            raise ValueError("Numeric word overlaps more than one row")
        if matches:
            matches[0].append(token)
        else:
            rows.append([token])
    return rows


def _columns(rows, width):
    # Complete-link clusters prevent a chain of adjacent words merging columns.
    tolerance = max(3.0, min(12.0, width * 0.022))
    clusters = []
    for ri, row in enumerate(rows):
        for token in row:
            x = center(token, 0)
            matches = [c for c in clusters if max([x, *c["x"]]) - min([x, *c["x"]]) <= tolerance]
            if len(matches) > 1:
                raise ValueError("Ambiguous numeric column cluster")
            if matches:
                matches[0]["x"].append(x)
                matches[0]["rows"].add(ri)
            else:
                clusters.append({"x": [x], "rows": {ri}})
    minimum = max(2, math.floor(len(rows) / 2) + 1)
    columns = sorted(median(c["x"]) for c in clusters if len(c["rows"]) >= minimum)
    if not columns:
        raise ValueError("No repeated numeric columns; keep the raw region")
    return columns


def _line_groups(tokens):
    groups = defaultdict(list)
    for token in tokens:
        groups[token["block"], token["line"]].append(token)
    return list(groups.values())


def _header_fields(tokens):
    groups = []
    for line in sorted(_line_groups(tokens), key=lambda g: min(t["bbox"][1] for t in g)):
        x0, x1 = min(t["bbox"][0] for t in line), max(t["bbox"][2] for t in line)
        match = [
            g for g in groups if min(g["x1"], x1) - max(g["x0"], x0) > 0.5 * min(g["x1"] - g["x0"], x1 - x0)
        ]
        if len(match) == 1:
            match[0]["words"].extend(line)
            match[0]["x0"], match[0]["x1"] = min(match[0]["x0"], x0), max(match[0]["x1"], x1)
        else:
            groups.append({"x0": x0, "x1": x1, "words": list(line)})
    return sorted(groups, key=lambda g: (g["x0"] + g["x1"]) / 2)


def recover_grid(pdf, pack):
    validate_pack(pack)
    words = pack["tokens"]
    numeric_rows = _numeric_rows(words)
    if len(numeric_rows) < 2:
        raise ValueError("At least two numeric rows are needed for geometric recovery")
    width = pack["pdf_rect"][2] - pack["pdf_rect"][0]
    xs = _columns(numeric_rows, width)
    limits = [-math.inf, *[(a + b) / 2 for a, b in zip(xs, xs[1:])], math.inf]

    def numeric_column(token):
        x = center(token, 0)
        ci = min(range(len(xs)), key=lambda i: abs(x - xs[i]))
        return ci if abs(x - xs[ci]) <= max(4, min(15, width * 0.03)) else None

    data_rows, unused_numbers = [], []
    for row in numeric_rows:
        cells = defaultdict(list)
        for token in row:
            ci = numeric_column(token)
            if ci is None:
                unused_numbers.append(token["id"])
            else:
                cells[ci].append(token)
        if len(cells) < max(1, math.ceil(len(xs) * 0.6)):
            unused_numbers.extend(t["id"] for group in cells.values() for t in group)
            continue
        if any(len(group) != 1 for group in cells.values()):
            raise ValueError("Multiple numeric words occupy one inferred result cell")
        data_rows.append(
            {"y": median(center(t, 1) for group in cells.values() for t in group), "numeric": cells}
        )
    first_top = min(t["bbox"][1] for group in data_rows[0]["numeric"].values() for t in group)
    left_edge = min(t["bbox"][0] for row in data_rows for t in row["numeric"].get(0, [])) - 2
    top_words = [t for t in words if t["bbox"][3] < first_top and center(t, 0) < left_edge]
    fields = _header_fields(top_words)
    if not fields:
        fields = [{"x0": pack["pdf_rect"][0], "x1": left_edge, "words": []}]
    field_x = [(f["x0"] + f["x1"]) / 2 for f in fields]
    field_limits = [pack["pdf_rect"][0] - 1, *[(a + b) / 2 for a, b in zip(field_x, field_x[1:])], left_edge]
    rules = horizontal_rules(pdf, pack)
    boundaries = sorted({pack["pdf_rect"][1] - 5, pack["pdf_rect"][3] + 5, *rules})

    def band_of(y):
        return next(i for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])) if lo <= y < hi)

    bands = []
    header_by_column = None
    previous_data_band = -1
    for bi in sorted({band_of(row["y"]) for row in data_rows}):
        rows = [row for row in data_rows if band_of(row["y"]) == bi]
        lo, hi = boundaries[bi : bi + 2]
        first_y = min(t["bbox"][1] for row in rows[:1] for g in row["numeric"].values() for t in g)
        # Search only source header lines after the preceding data band. A title
        # that fails to cover every result column cannot replace the site axis.
        header_start = boundaries[previous_data_band + 1] if previous_data_band >= 0 else boundaries[0]
        header_words = [
            t for t in words if header_start <= center(t, 1) < first_y and center(t, 0) >= left_edge
        ]
        header_lines = sorted(_line_groups(header_words), key=lambda g: min(t["bbox"][1] for t in g))
        inferred_headers = [[] for _ in xs]
        for line in header_lines:
            line_left, line_right = min(t["bbox"][0] for t in line), max(t["bbox"][2] for t in line)
            if sum(line_left <= x <= line_right for x in xs) > 1:
                continue  # A spanning parent title belongs to section context.
            for token in line:
                ci = next(i for i in range(len(xs)) if limits[i] <= center(token, 0) < limits[i + 1])
                inferred_headers[ci].append(token)
        fresh_headers = all(inferred_headers)
        if fresh_headers:
            header_by_column = inferred_headers
        if header_by_column is None:
            raise ValueError("No complete source header axis above the numeric rows")
        header_ids = {t["id"] for group in (inferred_headers if fresh_headers else []) for t in group}
        titles = [
            t
            for t in words
            if header_start <= center(t, 1) < first_y
            and t["id"] not in header_ids
            and t["id"] not in {w["id"] for f in fields for w in f["words"]}
        ]
        block_words = [t for t in words if lo <= center(t, 1) < hi and center(t, 0) < left_edge]
        # Keep an entire PDF cell line together, including long citations.
        field_lines = [[] for _ in fields]
        for line in _line_groups(block_words):
            x0, x1 = min(t["bbox"][0] for t in line), max(t["bbox"][2] for t in line)
            midpoint = (x0 + x1) / 2
            fi = min(
                range(len(fields)),
                key=lambda i: min(
                    abs(x0 - fields[i]["x0"]), abs(x1 - fields[i]["x1"]), abs(midpoint - field_x[i])
                ),
            )
            field_lines[fi].append(line)
        spanning_lines = []
        for fi, lines in enumerate(field_lines):
            for line in list(lines):
                x0, x1 = min(t["bbox"][0] for t in line), max(t["bbox"][2] for t in line)
                crossed = [
                    i
                    for i in range(len(fields))
                    if min(x1, field_limits[i + 1]) - max(x0, field_limits[i]) >= 0.2 * (x1 - x0)
                ]
                other_cells = any(
                    same_row(t["bbox"], other["bbox"])
                    for i in crossed
                    if i != fi
                    for candidate in field_lines[i]
                    for other in candidate
                    for t in line
                )
                if len(crossed) > 1 and not other_cells:
                    spanning_lines.append((crossed, line))
                    lines.remove(line)
        recovered_rows = []
        for row in rows:
            reference = next(iter(row["numeric"].values()))[0]["bbox"]
            values = []
            for fi, field in enumerate(fields):
                lines = field_lines[fi]
                aligned = [
                    t for line in lines if any(same_row(reference, t["bbox"]) for t in line) for t in line
                ]
                # Merged metadata may lie between body rows. Inherit only one
                # unique source line in this ruled band, never the nearest row.
                inherited = not aligned and len(lines) == 1
                selected = aligned or (lines[0] if inherited else [])
                values.append(
                    {
                        "header": selection(field["words"]),
                        "value": selection(selected),
                        "basis": "unique_metadata_line_in_ruled_band"
                        if inherited
                        else "row_overlap"
                        if aligned
                        else "unresolved",
                        "field": fi,
                    }
                )
            spans = []
            for crossed, line in spanning_lines:
                if any(same_row(reference, t["bbox"]) for t in line):
                    spans.append(
                        {
                            "fields": crossed,
                            "headers": [values[i]["header"] for i in crossed],
                            "value": selection(line),
                            "basis": "source_text_spans_multiple_metadata_axes_unresolved",
                        }
                    )
                    for i in crossed:
                        values[i]["value"] = selection([])
                        values[i]["basis"] = "covered_by_spanning_metadata"
            recovered_rows.append(
                {
                    "y": row["y"],
                    "fields": values,
                    "spanning_fields": spans,
                    "cells": [
                        {
                            "column": ci,
                            "header": selection(header_by_column[ci]),
                            "value": selection(row["numeric"].get(ci, [])),
                            "measurement": measurement(row["numeric"][ci][0]["text"])
                            if ci in row["numeric"]
                            else None,
                        }
                        for ci in range(len(xs))
                    ],
                }
            )
        bands.append(
            {
                "id": len(bands),
                "pdf_y": [lo, hi],
                "title": selection(titles),
                "header_basis": "source_header" if fresh_headers else "earlier_axis_same_numeric_columns",
                "rows": recovered_rows,
            }
        )
        previous_data_band = bi
    result = {
        "protocol": GRID_PROTOCOL,
        "token_pack_sha256": pack["sha256"],
        "pdf_sha256": pack["pdf_sha256"],
        "page": pack["page"],
        "region_identity": pack["region_identity"],
        "horizontal_rules": rules,
        "numeric_column_centers": xs,
        "metadata_headers": [selection(f["words"]) for f in fields],
        "bands": bands,
        "unused_numeric_token_ids": sorted(set(unused_numbers)),
        "qualification": "Geometric structure only. Repeated numeric columns and ruled-band metadata do not establish scientific roles, units, comparability or extraction accuracy. No source values are invented or normalized.",
    }
    return dict(result, sha256=digest(result))
