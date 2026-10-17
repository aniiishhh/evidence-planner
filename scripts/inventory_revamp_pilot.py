"""Rebuild the M1 source inventory from frozen selection notes; no inference."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image

BASE = Path("data/revamp/pilot-v1")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def caption(raw, item):
    return " ".join(
        raw["texts"][int(ref["$ref"].rsplit("/", 1)[-1])]["text"]
        for ref in item.get("captions", [])
        if ref["$ref"].startswith("#/texts/")
    )


def build():
    selection = read(BASE / "selection.json")
    papers = {p["paper_id"]: p for p in read("data/corpus/manifest.json")["papers"]}
    extractions = {p["paper_id"]: p for p in read("artifacts/extraction-corpus.json")}
    bindings = {
        (r["paper_id"], r["region"]): r for r in selection["source_confirmed_caption_bindings"]
    }
    all_regions, cohort = [], []
    assert 12 <= len(selection["papers"]) <= 15
    assert len({p["paper_id"] for p in selection["papers"]}) == len(selection["papers"])
    for chosen in selection["papers"]:
        pid = chosen["paper_id"]
        paper, extraction = papers[pid], extractions[pid]
        assert sha(paper["pdf_path"]) == paper["sha256"], pid
        assert extraction["status"] == "complete"
        assert extraction["config"]["sha256"] == paper["sha256"]
        folder = Path(extraction["output"])
        docfile, regionfile = folder / "document.json", folder / "regions.json"
        raw, crops = read(docfile), read(regionfile)
        assert len(chosen["picture_visual_labels"]) == len(raw["pictures"])
        local = []
        for kind, key in (("table", "tables"), ("picture", "pictures")):
            assert len(raw[key]) == extraction[key]
            for index, item in enumerate(raw[key]):
                short = f"{kind}:{index}"
                label = (
                    chosen["picture_visual_labels"][index]
                    if kind == "picture"
                    else chosen["table_visual_overrides"].get(str(index), "table:tabular")
                )
                visual_kind, subtype = label.split(":", 1)
                assert visual_kind in {"table", "chart", "diagram", "screenshot", "mixed", "other", "unresolved"}
                regions = []
                for crop in crops:
                    if crop["kind"] != kind or crop["index"] != index:
                        continue
                    with Image.open(crop["crop"]) as image:
                        size = list(image.size)
                    regions.append({**crop, "image_sha256": sha(crop["crop"]), "pixel_size": size})
                cells = item.get("data", {}).get("table_cells", [])
                row = {
                    "id": f"{pid}-{kind}-{index}",
                    "paper_id": pid,
                    "detection_kind": kind,
                    "detection_index": index,
                    "docling_ref": item["self_ref"],
                    "pages": sorted({p["page_no"] for p in item.get("prov", [])}),
                    "original_caption": caption(raw, item),
                    "source_confirmed_label": bindings.get((pid, short)),
                    "visual_kind": visual_kind,
                    "visual_subtype": subtype,
                    "review_method": "agent_visual_contact_sheet_layout_review",
                    "review_note": chosen["region_review_notes"].get(short),
                    "disposition": "retain_low_priority_non_evidence"
                    if subtype in {"logo", "website_logos", "code_fragment", "table_of_contents"}
                    else "retain_for_ingestion_development",
                    "crop_status": "available" if regions else "missing",
                    "regions": regions,
                    "raw_grid_summary": {
                        "rows": item.get("data", {}).get("num_rows"),
                        "columns": item.get("data", {}).get("num_cols"),
                        "cells": len(cells),
                        "spanning_cells": sum(c.get("row_span", 1) > 1 or c.get("col_span", 1) > 1 for c in cells),
                        "qualification": "Automatic Docling structure, not validated row/header attribution.",
                    } if kind == "table" else None,
                    "ingestion_status": "not_run_in_revamp",
                }
                local.append(row)
        assert len(local) == extraction["tables"] + extraction["pictures"]
        assert all(row["crop_status"] == "available" for row in local)
        for key in chosen["region_review_notes"]:
            kind, number = key.split(":")
            assert any(r["detection_kind"] == kind and r["detection_index"] == int(number) for r in local)
        headings = [
            {"ref": t["self_ref"], "text": t["text"], "pages": sorted({p["page_no"] for p in t.get("prov", [])})}
            for t in raw["texts"] if t.get("label") == "section_header"
        ]
        method_headings = [h for h in headings if re.search(r"method|approach|architecture|system description|exemplar memory|model components|evaluation setup|experimental setup|observation space|action space", h["text"], re.I)]
        representatives = [f"{pid}-table-{chosen['representative_table_index']}"] + [
            f"{pid}-picture-{i}" for i in chosen["representative_picture_indices"]
        ]
        assert set(representatives) <= {r["id"] for r in local}
        cohort.append({
            "paper_id": pid,
            "short_name": chosen["short_name"],
            "title": paper["title"],
            "abstract_url": paper["abstract_url"],
            "pdf_path": paper["pdf_path"],
            "pdf_sha256": paper["sha256"],
            "pdf_pages": paper["pages"],
            "historical_split": paper["split"],
            "revamp_role": "development_cohort_not_held_out",
            "reason": chosen["reason"],
            "anticipated_difficulty": chosen["anticipated_difficulty"],
            "coverage_tags": chosen["coverage_tags"],
            "extraction_run": extraction["runid"],
            "document_path": str(docfile),
            "document_sha256": sha(docfile),
            "crop_manifest_path": str(regionfile),
            "crop_manifest_sha256": sha(regionfile),
            "detected_tables": extraction["tables"],
            "detected_pictures": extraction["pictures"],
            "raw_text_elements": len(raw["texts"]),
            "visual_kind_counts": dict(sorted(Counter(r["visual_kind"] for r in local).items())),
            "representative_region_ids": representatives,
            "context_heading_candidates": method_headings,
            "context_status": "Source section anchors only; new text chunking has not run.",
        })
        all_regions.extend(local)
    ids = {r["id"] for r in all_regions}
    assert len(ids) == len(all_regions)
    for binding in selection["source_confirmed_caption_bindings"]:
        assert binding["paper_id"] + "-" + binding["region"].replace(":", "-") in ids
    by_id = {r["id"]: r for r in all_regions}
    views = []
    view_folder = Path("artifacts/revamp-pilot-v1/panel-views")
    view_folder.mkdir(parents=True, exist_ok=True)
    for spec in selection["panel_view_specs"]:
        parent = by_id[spec["parent_id"]]
        assert len(parent["regions"]) == 1
        source = parent["regions"][0]
        with Image.open(source["crop"]) as original:
            for child in spec["children"]:
                left, top, right, bottom = child["normalized_crop_bounds"]
                assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1
                box = [round(left * original.width), round(top * original.height), round(right * original.width), round(bottom * original.height)]
                target = view_folder / f"{parent['id']}-{child['label']}.png"
                original.crop(box).save(target)
                views.append({
                    "id": f"{parent['id']}::{child['label']}",
                    "parent_id": parent["id"],
                    "paper_id": parent["paper_id"],
                    "page": source["page"],
                    "parent_crop": source["crop"],
                    "parent_crop_sha256": source["image_sha256"],
                    "pixel_bounds_in_parent": box,
                    "coordinate_origin": "TOPLEFT",
                    "crop": str(target),
                    "crop_sha256": sha(target),
                    "context_policy": spec["context_policy"],
                    "status": "visual_development_view_not_published_evidence",
                })
    summary = {
        "papers": len(cohort),
        "pdf_pages": sum(p["pdf_pages"] for p in cohort),
        "detected_tables": sum(p["detected_tables"] for p in cohort),
        "detected_pictures": sum(p["detected_pictures"] for p in cohort),
        "detected_regions": len(all_regions),
        "raw_text_elements": sum(p["raw_text_elements"] for p in cohort),
        "visual_kind_counts": dict(sorted(Counter(r["visual_kind"] for r in all_regions).items())),
        "low_priority_regions": sum(r["disposition"] == "retain_low_priority_non_evidence" for r in all_regions),
        "missing_crops": sum(r["crop_status"] != "available" for r in all_regions),
        "inference_calls": 0,
        "panel_views": len(views),
    }
    write(BASE / "panel-views.json", {
        "protocol": "revamp-pilot-panel-views-v1",
        "selection_sha256": sha(BASE / "selection.json"),
        "qualification": "Overlapping visual partition aids linked to parents, not additional independent figures or validated per-series source anchors. Always retain complete source and caption/legend context.",
        "views": views,
    })
    write(BASE / "inventory.json", {
        "protocol": "revamp-pilot-region-inventory-v1",
        "selection_sha256": sha(BASE / "selection.json"),
        "summary": summary,
        "qualification": "Complete enumeration of existing Docling detections in these 15 papers, not true PDF detection recall or validated source measurements. Visual review classifies layout; no VLM calls or new ingestion occurred. Overlapping detections and mixed panels are retained.",
        "regions": all_regions,
    })
    write(BASE / "manifest.json", {
        "protocol": "revamp-pilot-cohort-v1",
        "date": selection["date"],
        "status": "M1_complete_M2_not_started",
        "input_bindings": {
            name: sha(name) for name in [
                str(BASE / "selection.json"), "data/corpus/manifest.json",
                "artifacts/extraction-corpus.json", "scripts/inventory_revamp_pilot.py",
            ]
        },
        "inventory_path": str(BASE / "inventory.json"),
        "inventory_sha256": sha(BASE / "inventory.json"),
        "panel_views_path": str(BASE / "panel-views.json"),
        "panel_views_sha256": sha(BASE / "panel-views.json"),
        "source_page_review": selection["source_pages_visually_reviewed"],
        "summary": summary,
        "first_three_paper_slice": selection["first_three_paper_slice"],
        "selection_exclusions": selection["candidate_exclusions"],
        "deferred_papers": len(papers) - len(cohort),
        "papers": cohort,
    })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(build(), sort_keys=True))


if __name__ == "__main__":
    main()
