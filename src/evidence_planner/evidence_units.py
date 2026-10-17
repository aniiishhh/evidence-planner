"""Table and figure evidence units for mixed-evidence retrieval.

The frozen text index (``text_indexing.text_records``) embeds only Docling
paragraphs. Tables and figure captions/crops were therefore unreachable by
retrieval, which explains most "measurement absent from retrieved text"
failures in the v1 source-QA study. This module turns every Docling table and
picture into a source-linked unit without changing any frozen generation:

- table units keep the caption, the Docling grid serialized row by row and the
  original PDF words inside the recorded table rectangle (a second, independent
  reading for damaged grids), plus the published table crop;
- figure units keep the caption and crop for question-aware visual reading.

Units are data, never instructions. Printed labels ("Table 2", "Figure 3") come
only from caption text; Docling indices are never assumed to equal printed
numbers.
"""

import hashlib
import json
import re
from pathlib import Path

UNITS_PROTOCOL = "evidence-units-v1"
MAX_GRID_CHARS = 9000
MAX_PDF_TEXT_CHARS = 6000
LABEL = re.compile(
    r"^\s*(?P<kind>table|tab\.|figure|fig\.)\s*(?P<number>[A-Z]?\d+[a-z]?|[IVXL]+)\b",
    re.I,
)


def printed_label(caption):
    """Return ('table'|'figure', 'Table 2') from a caption, or (None, None)."""
    match = LABEL.match(caption or "")
    if not match:
        return None, None
    kind = "table" if match["kind"].lower().startswith("tab") else "figure"
    return kind, f"{kind.title()} {match['number'].upper() if match['number'].isalpha() else match['number']}"


def caption_text(raw, item):
    return " ".join(
        raw["texts"][int(ref["$ref"].split("/")[-1])]["text"]
        for ref in item.get("captions", [])
        if ref["$ref"].startswith("#/texts/")
    ).strip()


def serialize_grid(grid):
    """Preserve every column, including equal measurements and spanning cells.

    Repeated text is not evidence of a merged cell. Keep the rectangular grid;
    the repeated span labels are useful context for the columns below them.
    """
    lines = []
    for row in grid:
        cells = []
        for cell in row:
            text = " ".join((cell.get("text") or "").split())
            cells.append(text)
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _orphan_captions(raw, used):
    """Unlinked caption texts by page, for tables/pictures Docling left uncaptioned."""
    found = {}
    for index, text in enumerate(raw["texts"]):
        ref = f"#/texts/{index}"
        if text.get("label") != "caption" or ref in used:
            continue
        kind, label = printed_label(text.get("text", ""))
        if not kind:
            continue
        page = (text.get("prov") or [{}])[0].get("page_no")
        found.setdefault((kind, page), []).append({"ref": ref, "text": text["text"].strip(), "label": label})
    return found


def pdf_region_text(pdf, page_number, rect):
    """Original PDF words inside a recorded top-left-origin rectangle."""
    import pymupdf

    with pymupdf.open(pdf) as document:
        if not 1 <= page_number <= len(document):
            return ""
        page = document[page_number - 1]
        clip = pymupdf.Rect(rect) & page.rect
        if clip.is_empty:
            return ""
        return page.get_text("text", clip=clip, sort=True).strip()


def unit_records(extractions, papers, *, root=".", read_pdf=True):
    """Build deterministic table/figure unit records for complete extractions."""
    root = Path(root)
    records = []
    for extraction in extractions:
        if extraction["status"] != "complete":
            continue
        folder = root / extraction["output"]
        raw = json.loads((folder / "document.json").read_text())
        regions_path = folder / "regions.json"
        regions = json.loads(regions_path.read_text()) if regions_path.exists() else []
        paper = papers[extraction["paper_id"]]
        used = {
            ref["$ref"]
            for key in ("tables", "pictures")
            for item in raw[key]
            for ref in item.get("captions", [])
        }
        orphans = _orphan_captions(raw, used)
        for detection, key in (("table", "tables"), ("figure", "pictures")):
            for index, item in enumerate(raw[key]):
                caption = caption_text(raw, item)
                prov = (item.get("prov") or [{}])[0]
                page = prov.get("page_no")
                caption_source = "docling_link" if caption else None
                if not caption:
                    pool = orphans.get((detection, page), [])
                    # An ambiguous page must not silently pair captions FIFO.
                    if len(pool) == 1:
                        orphan = pool.pop(0)
                        caption, caption_source = orphan["text"], "same_page_unlinked_caption"
                kind, label = printed_label(caption)
                # Docling sometimes detects a figure as a table (and vice versa);
                # the caption's printed kind is the user-facing identity.
                unit_kind = kind or detection
                crop = next(
                    (
                        r
                        for r in regions
                        if r["kind"] == ("table" if detection == "table" else "picture")
                        and r["index"] == index
                    ),
                    None,
                )
                grid_text, pdf_text = "", ""
                if detection == "table":
                    grid_text = serialize_grid(item["data"].get("grid", []))
                    if read_pdf and crop and page:
                        try:
                            pdf_text = pdf_region_text(
                                root / paper["pdf_path"], page, crop["transform"]["pdf_rect"]
                            )
                        except (RuntimeError, ValueError, KeyError):
                            pdf_text = ""
                truncated = len(grid_text) > MAX_GRID_CHARS or len(pdf_text) > MAX_PDF_TEXT_CHARS
                body = "\n".join(
                    part
                    for part in (
                        f"{label or unit_kind.title() + ' (unlabelled)'} — {paper['title']}",
                        f"Caption: {caption}" if caption else "Caption: not recovered",
                        "Docling grid (row | cells):\n" + grid_text[:MAX_GRID_CHARS] if grid_text else "",
                        "Original PDF words in the table region:\n" + pdf_text[:MAX_PDF_TEXT_CHARS]
                        if pdf_text
                        else "",
                    )
                    if part
                )
                header_rows = "\n".join(grid_text.splitlines()[:3])
                row_names = ", ".join(
                    line.split(" | ")[0] for line in grid_text.splitlines()[3:40] if line.split(" | ")[0]
                )
                retrieval = "\n".join(
                    part
                    for part in (
                        paper["title"],
                        label or "",
                        caption,
                        header_rows,
                        f"Rows: {row_names}" if row_names else "",
                    )
                    if part
                )[:2400]
                record = {
                    "id": f"{paper['paper_id']}-{detection}{index}",
                    "paper_id": paper["paper_id"],
                    "label": unit_kind,
                    "detection_kind": detection,
                    "docling_index": index,
                    "printed_label": label,
                    "caption": caption,
                    "caption_source": caption_source,
                    "page": page,
                    "crop": crop["crop"] if crop else None,
                    "crop_sha256": hashlib.sha256((root / crop["crop"]).read_bytes()).hexdigest()
                    if crop and (root / crop["crop"]).exists()
                    else None,
                    "content": retrieval,
                    "body": body,
                    "truncated": truncated,
                    "has_grid": bool(grid_text),
                    "has_pdf_text": bool(pdf_text),
                    "representation": f"docling_{detection}_unit",
                    "source_sha256": extraction["config"]["sha256"],
                    "extraction_run": extraction["runid"],
                }
                record["sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
                records.append(record)
    return records


def label_index(records):
    """(paper_id, normalized printed label) -> unit IDs. Exact posting lookup."""
    index = {}
    for record in records:
        if record.get("printed_label"):
            index.setdefault((record["paper_id"], record["printed_label"].lower()), []).append(record["id"])
    return index


REFERENCE = re.compile(r"\b(table|tab\.|figure|fig\.)\s*([A-Z]?\d+[a-z]?|[IVXL]+)\b", re.I)


def referenced_labels(question):
    """Printed table/figure labels named in a question, normalized like captions."""
    labels = []
    for match in REFERENCE.finditer(question):
        kind = "table" if match[1].lower().startswith("tab") else "figure"
        number = match[2].upper() if match[2].isalpha() else match[2]
        label = f"{kind.title()} {number}".lower()
        if label not in labels:
            labels.append(label)
    return labels
