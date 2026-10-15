"""Restartable Docling parsing and PyMuPDF crops. No reference answers as input."""

import hashlib
import importlib.metadata
import json
import re
from pathlib import Path
from time import perf_counter

import pymupdf


def crop_region(page, bbox, destination, *, dpi=144):
    """Docling bbox -> PyMuPDF unrotated PDF coordinate space.

    Docling page bbox values are measured in PDF points. Bottom-left origin
    reverses y. Native rotation/crop-box special cases are refused pending tests,
    rather than publishing a crop with silently incorrect provenance.
    """
    if page.rotation or page.cropbox != page.mediabox:
        raise ValueError("Rotated or cropped source pages require an explicit coordinate transform")
    height = page.rect.height
    if str(bbox.get("coord_origin", "TOPLEFT")).upper() == "BOTTOMLEFT":
        rect = pymupdf.Rect(bbox["l"], height - bbox["t"], bbox["r"], height - bbox["b"])
    else:
        rect = pymupdf.Rect(bbox["l"], bbox["t"], bbox["r"], bbox["b"])
    rect = rect & page.rect
    if rect.is_empty or rect.is_infinite:
        raise ValueError("Invalid crop rectangle")
    page.get_pixmap(clip=rect, dpi=dpi).save(str(destination))
    return {
        "pdf_rect": list(rect),
        "dpi": dpi,
        "pixel_size": [round(rect.width * dpi / 72), round(rect.height * dpi / 72)],
    }


def numeric_candidate(text):
    """Keep unambiguous printed numerals; do not infer units/column roles."""
    clean = text.strip().replace("−", "-")
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(%)?", clean)
    if not match:
        return None
    return {
        "raw_value": match[1],
        "explicit_unit": "percent" if match[2] else None,
        "printed_decimal_places": len(match[1].partition(".")[2]),
        "normalization_status": "needs_header_context",
    }


def extract(pdf, outroot="data/extracted", *, ocr=False, page_range=None):
    # Heavy imports only in this command, not in the query process.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf = Path(pdf)
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    config = {
        "docling": importlib.metadata.version("docling"),
        "sha256": digest,
        "ocr": ocr,
        "table_mode": "accurate",
        "cell_matching": True,
        "page_range": page_range,
        "schema": "raw-extraction-v1",
    }
    runid = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(outroot) / pdf.stem / runid
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("status") == "complete":
        return json.loads(manifest.read_text())
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    options = PdfPipelineOptions(do_ocr=ocr, do_table_structure=True)
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    options.table_structure_options.do_cell_matching = True
    options.accelerator_options = AcceleratorOptions(num_threads=4, device="cpu")
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    kwargs = {"page_range": tuple(page_range)} if page_range else {}
    result = converter.convert(pdf, **kwargs)
    document = result.document
    raw = document.export_to_dict()
    (out / "document.json").write_text(json.dumps(raw, indent=2) + "\n")
    (out / "document.md").write_text(document.export_to_markdown())
    candidates, regions, failures = [], [], []
    with pymupdf.open(pdf) as source:
        for kind, items in (("table", raw.get("tables", [])), ("picture", raw.get("pictures", []))):
            for i, item in enumerate(items):
                for pi, prov in enumerate(item.get("prov", [])):
                    crop = out / f"{kind}-{i}-page{prov['page_no']}-{pi}.png"
                    try:
                        transform = crop_region(source[prov["page_no"] - 1], prov["bbox"], crop)
                        regions.append(
                            {
                                "kind": kind,
                                "index": i,
                                "page": prov["page_no"],
                                "bbox": prov["bbox"],
                                "crop": str(crop),
                                "transform": transform,
                                "captions": item.get("captions", []),
                            }
                        )
                    except Exception as e:
                        failures.append({"kind": kind, "index": i, "page": prov["page_no"], "error": str(e)})
                if kind == "table":
                    for cell in item.get("data", {}).get("table_cells", []):
                        parsed = numeric_candidate(cell.get("text", ""))
                        if parsed:
                            candidates.append(
                                {
                                    "table_index": i,
                                    "table_ref": item.get("self_ref"),
                                    "provenance": item.get("prov", []),
                                    "cell": cell,
                                    **parsed,
                                    "source_sha256": digest,
                                    "status": "candidate_not_validated_observation",
                                }
                            )
    (out / "numeric-candidates.json").write_text(json.dumps(candidates, indent=2) + "\n")
    (out / "regions.json").write_text(json.dumps(regions, indent=2) + "\n")
    report = {
        "status": "complete" if str(result.status.value) == "success" else "partial",
        "config": config,
        "runid": runid,
        "output": str(out),
        "tables": len(raw.get("tables", [])),
        "pictures": len(raw.get("pictures", [])),
        "texts": len(raw.get("texts", [])),
        "numeric_candidates": len(candidates),
        "crops": len(regions),
        "crop_failures": failures,
        "elapsed_ms": (perf_counter() - start) * 1000,
        "qualification": "Automatic raw parsing; numerical candidates need metric/method/context linking before publication.",
    }
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    return report
