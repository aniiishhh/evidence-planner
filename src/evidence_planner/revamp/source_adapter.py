"""Question-independent Docling/PDF source packs; no interpreted values or runtime publication."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf

PROTOCOL = "evidence-source-context-v1"
DEFAULT_SETTINGS = {"chunk_budget": 384, "overlap_budget": 48, "nearby_pdf_points": 90}
MENTION = re.compile(r"\b(table|tab\.?|figure|fig\.?)\s*(\d+[a-z]?)(?!\w)", re.I)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def resolve(raw, ref):
    node = raw
    for part in ref.removeprefix("#/").split("/"):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def box(raw, prov):
    """Docling rectangle to original-page, top-left PDF points."""
    b = prov["bbox"]
    if b["coord_origin"] == "BOTTOMLEFT":
        height = raw["pages"][str(prov["page_no"])]["size"]["height"]
        rect = [b["l"], height - b["t"], b["r"], height - b["b"]]
    elif b["coord_origin"] == "TOPLEFT":
        rect = [b["l"], b["t"], b["r"], b["b"]]
    else:
        raise ValueError("Unknown coordinate origin")
    if not all(math.isfinite(x) for x in rect) or not (rect[0] < rect[2] and rect[1] < rect[3]):
        raise ValueError("Invalid source rectangle")
    return rect


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return intersection / smaller if smaller else 0


def reading_order(raw):
    """Traverse groups and region children; distinguish figure text from prose."""
    seen, rows = set(), []

    def walk(ref, owner=None):
        if ref in seen:
            raise ValueError(f"Repeated/cyclic document child: {ref}")
        seen.add(ref)
        item = resolve(raw, ref)
        if ref.startswith(("#/tables/", "#/pictures/")):
            owner = ref
        rows.append((ref, owner, True))
        for child in item.get("children", []):
            walk(child["$ref"], owner)

    walk("#/body")
    for key in ("texts", "tables", "pictures"):
        for item in raw.get(key, []):
            if item["self_ref"] not in seen:
                # Preserve orphaned nodes, but do not silently retrieve them as body prose.
                rows.append((item["self_ref"], None, False))
    return rows


def heading_key(text, level):
    match = re.match(r"^(\d+(?:\.\d+)*|[A-Z](?:\.\d+)*)[.\s]+", text)
    if match:
        return match[1].split(".")
    return [f"unnumbered:{level}:{text}"]


def budget_units(text):
    """Deterministic estimate, NOT an embedding/VLM tokenizer's token count."""
    return [(m.start(), m.end(), max(1, math.ceil(len(m[0].encode("utf-8")) / 4)))
            for m in re.finditer(r"\w{1,4}|[^\w\s]", text)]


def split_paragraph(text, budget=384, overlap_budget=48):
    if budget < 8 or not 0 <= overlap_budget < budget:
        raise ValueError("Require budget >= 8 and 0 <= overlap < budget")
    units = budget_units(text)
    if not units:
        return []
    chunks, start = [], 0
    while start < len(units):
        end, total = start, 0
        while end < len(units) and total + units[end][2] <= budget:
            total += units[end][2]
            end += 1
        left = 0 if start == 0 else units[start][0]
        right = len(text) if end == len(units) else units[end][0]
        chunks.append((left, right, total))
        if end == len(units):
            break
        next_start, reused = end, 0
        while next_start > start + 1 and reused + units[next_start - 1][2] <= overlap_budget:
            next_start -= 1
            reused += units[next_start][2]
        start = next_start
    return chunks


def labels(text):
    return {("table" if m[1].lower().startswith("tab") else "figure", m[2].lower())
            for m in MENTION.finditer(text)}


def adapt(paper, inventory, panel_views, settings=None):
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    split_paragraph("validate settings", settings["chunk_budget"], settings["overlap_budget"])
    for path_key, hash_key in (("pdf_path", "pdf_sha256"), ("document_path", "document_sha256"),
                               ("crop_manifest_path", "crop_manifest_sha256")):
        if sha(paper[path_key]) != paper[hash_key]:
            raise ValueError(f"Pinned input changed: {paper[path_key]}")
    raw, pid = read(paper["document_path"]), paper["paper_id"]
    selected = [r for r in inventory if r["paper_id"] == pid]
    if len(selected) != len(raw["tables"]) + len(raw["pictures"]):
        raise ValueError("Region inventory does not match Docling detections")
    words, page_sizes = {}, {}
    with pymupdf.open(paper["pdf_path"]) as pdf:
        for page_no, page in enumerate(pdf, 1):
            if page.rotation or tuple(page.cropbox) != tuple(page.mediabox):
                raise ValueError("Rotated/cropped pages need an explicit coordinate transform")
            page_sizes[page_no] = [page.rect.width, page.rect.height]
            words[page_no] = [{"id": f"{pid}:p{page_no}:w{i}", "bbox_pdf_top_left": list(w[:4]),
                               "text": w[4], "block": w[5], "line": w[6], "word": w[7]}
                              for i, w in enumerate(page.get_text("words"))]

    anchors = []

    def anchor(ref, prov, suffix, crop=None):
        rect, page_no = box(raw, prov), prov["page_no"]
        width, height = page_sizes[page_no]
        if rect[0] < -1 or rect[1] < -1 or rect[2] > width + 1 or rect[3] > height + 1:
            raise ValueError("Source rectangle outside PDF page")
        record = {"id": f"{pid}:{ref.removeprefix('#/')}:{suffix}", "page": page_no,
                  "docling_ref": ref, "bbox_pdf_top_left": rect, "raw_prov": prov,
                  "granularity": "paragraph_or_region_not_precise_value",
                  "word_ids": [w["id"] for w in words[page_no] if overlap(w["bbox_pdf_top_left"], rect) >= .5]}
        if crop:
            if sha(crop["crop"]) != crop["image_sha256"]:
                raise ValueError(f"Crop hash changed: {crop['crop']}")
            if any(abs(x - y) > .1 for x, y in zip(rect, crop["transform"]["pdf_rect"], strict=True)):
                raise ValueError("Crop and Docling coordinates disagree")
            record.update(crop_path=crop["crop"], crop_sha256=crop["image_sha256"], transform=crop["transform"])
        anchors.append(record)
        return record["id"]

    regions, by_ref = [], {}
    for row in selected:
        item = resolve(raw, row["docling_ref"])
        region = {"id": row["id"], "docling_ref": item["self_ref"], "visual_kind": row["visual_kind"],
                  "visual_subtype": row["visual_subtype"], "disposition": row["disposition"],
                  "review_note": row["review_note"], "original_caption": row["original_caption"],
                  "source_confirmed_label": row["source_confirmed_label"],
                  "anchor_ids": [], "caption_refs": [x["$ref"] for x in item.get("captions", [])],
                  "footnote_refs": [x["$ref"] for x in item.get("footnotes", [])],
                  "raw_item": item, "status": "source_candidate_not_interpreted",
                  "links": [], "overlap_region_ids": [], "panel_view_ids": []}
        for i, prov in enumerate(item.get("prov", [])):
            crops = [c for c in row["regions"] if c["page"] == prov["page_no"]
                     and max(abs(x - y) for x, y in zip(box(raw, prov), c["transform"]["pdf_rect"], strict=True)) < .1]
            region["anchor_ids"].append(anchor(item["self_ref"], prov, f"region-{i}", crops[0] if crops else None))
        if not region["anchor_ids"]:
            region["status"] = "unresolved_missing_geometry"
        regions.append(region)
        by_ref[item["self_ref"]] = region

    text_items, sections, stack, references = [], [], [], False
    for order, (ref, owner, reachable) in enumerate(reading_order(raw)):
        if not ref.startswith("#/texts/"):
            continue
        item = resolve(raw, ref)
        text, label = item["text"], item["label"]
        furniture = item.get("content_layer") == "furniture" or label in {"page_header", "page_footer"}
        if label in {"section_header", "title"} and owner is None and not furniture and reachable:
            key = heading_key(text, item.get("level", 1))
            if key[0].startswith("unnumbered:"):
                stack = []
            else:
                while stack and (len(stack[-1]["key"]) >= len(key) or stack[-1]["key"] != key[:len(stack[-1]["key"])]):
                    stack.pop()
            section = {"id": f"{pid}:section:{ref}", "ref": ref, "text": text, "key": key,
                       "parent_id": stack[-1]["id"] if stack else None}
            sections.append(section)
            stack.append(section)
            references = bool(re.fullmatch(r"\s*(?:\d+[.\s]+)?(?:references|bibliography)\s*", text, re.I))
        reason = ("orphan" if not reachable else "furniture" if furniture else
                  "references" if references else "region_internal" if owner and label != "caption" else
                  "heading" if label in {"section_header", "title"} else
                  "footnote" if label == "footnote" else "empty" if not text.strip() else None)
        ids = [anchor(ref, prov, f"text-{i}") for i, prov in enumerate(item.get("prov", []))]
        if not ids and reason is None:
            reason = "missing_geometry"
        text_items.append({"id": f"{pid}:paragraph:{ref}", "ref": ref, "order": order,
                           "raw_item": item, "owner_region_id": by_ref[owner]["id"] if owner else None,
                           "section_ids": [s["id"] for s in stack], "section_path": [s["text"] for s in stack],
                           "anchor_ids": ids, "excluded_reason": reason, "default_retrievable": reason is None})

    by_text = {t["ref"]: t for t in text_items}
    by_anchor = {a["id"]: a for a in anchors}
    label_map = defaultdict(set)
    for r in regions:
        # Only the leading caption label defines identity; other figures mentioned in a caption do not.
        match = MENTION.match(r["original_caption"].strip())
        if match:
            for label_key in labels(match[0]):
                label_map[label_key].add(r["id"])
        for field, relation in (("caption_refs", "caption"), ("footnote_refs", "footnote")):
            for ref in r[field]:
                if ref not in by_text:
                    raise ValueError(f"Missing explicit {relation}: {ref}")
                r["links"].append({"text_ref": ref, "relation": relation, "basis": "docling_explicit"})
        for reference in r["raw_item"].get("references", []):
            ref = reference["$ref"]
            if ref in by_text:
                r["links"].append({"text_ref": ref, "relation": "referring_passage", "basis": "docling_explicit"})
    for i, a in enumerate(regions):
        for b in regions[i + 1:]:
            if any(x["page"] == y["page"] and overlap(x["bbox_pdf_top_left"], y["bbox_pdf_top_left"]) >= .8
                   for x in (by_anchor[k] for k in a["anchor_ids"])
                   for y in (by_anchor[k] for k in b["anchor_ids"])):
                a["overlap_region_ids"].append(b["id"])
                b["overlap_region_ids"].append(a["id"])

    by_id = {r["id"]: r for r in regions}
    for r in regions:
        if r["caption_refs"]:
            continue
        for sibling_id in r["overlap_region_ids"]:
            sibling = by_id[sibling_id]
            for ref in sibling["caption_refs"]:
                r["links"].append({"text_ref": ref, "relation": "overlapping_caption_candidate",
                                   "basis": "overlapping_detection", "via_region_id": sibling_id, "ambiguous": True})
            match = MENTION.match(sibling["original_caption"].strip())
            if match:
                for label_key in labels(match[0]):
                    label_map[label_key].add(r["id"])

    unresolved_mentions = []
    for t in text_items:
        if not t["default_retrievable"] or t["raw_item"]["label"] == "caption":
            continue
        for label_key in sorted(labels(t["raw_item"]["text"])):
            candidates = sorted(label_map[label_key])
            parent_match = not candidates and label_key[0] == "figure" and label_key[1][-1].isalpha()
            if parent_match:
                candidates = sorted(label_map[("figure", label_key[1][:-1])])
                if candidates:
                    unresolved_mentions.append({"text_ref": t["ref"], "label": list(label_key),
                                                "candidate_region_ids": candidates, "reason": "parent_found_subpanel_unresolved"})
            if len(candidates) != 1:
                unresolved_mentions.append({"text_ref": t["ref"], "label": list(label_key),
                                            "candidate_region_ids": candidates, "reason": "ambiguous" if candidates else "no_caption_match"})
            for r in regions:
                if r["id"] in candidates:
                    r["links"].append({"text_ref": t["ref"], "relation": "referring_passage",
                                       "basis": "parent_figure_candidate" if parent_match else "explicit_label_candidate",
                                       "requested_label": list(label_key), "ambiguous": len(candidates) != 1 or bool(parent_match)})
    for r in regions:
        # Spatial context remains a candidate, never evidence that a paragraph describes this table.
        candidates = []
        for t in text_items:
            if t["excluded_reason"] not in {None, "footnote"} or t["raw_item"]["label"] == "caption":
                continue
            for aid in r["anchor_ids"]:
                a = by_anchor[aid]
                for tid in t["anchor_ids"]:
                    b = by_anchor[tid]
                    if a["page"] != b["page"]:
                        continue
                    x, y = a["bbox_pdf_top_left"], b["bbox_pdf_top_left"]
                    gap = max(0, y[1] - x[3], x[1] - y[3])
                    if min(x[2], y[2]) <= max(x[0], y[0]) or overlap(x, y) > .1:
                        continue
                    if gap <= settings["nearby_pdf_points"]:
                        candidates.append((gap, t["order"], t["ref"]))
        used = {link["text_ref"] for link in r["links"]}
        for distance, _, ref in sorted(set(candidates)):
            if ref not in used:
                r["links"].append({"text_ref": ref, "relation": "nearby_context_candidate",
                                   "basis": "same_page_horizontal_overlap", "ambiguous": True,
                                   "distance_pdf_points": distance})
                used.add(ref)
            if sum(x["relation"] == "nearby_context_candidate" for x in r["links"]) >= 3:
                break

    panels = [p for p in panel_views if p["paper_id"] == pid]
    for panel in panels:
        if sha(panel["crop"]) != panel["crop_sha256"]:
            raise ValueError("Panel crop changed")
        by_id[panel["parent_id"]]["panel_view_ids"].append(panel["id"])
    passages = []
    for t in text_items:
        if not t["default_retrievable"]:
            continue
        linked = [{"region_id": r["id"], **link} for r in regions for link in r["links"] if link["text_ref"] == t["ref"]]
        for i, (start, end, units) in enumerate(split_paragraph(t["raw_item"]["text"], settings["chunk_budget"], settings["overlap_budget"])):
            passages.append({"id": f"{t['id']}:chunk-{i}", "parent_paragraph_id": t["id"],
                             "text": t["raw_item"]["text"][start:end], "char_span": [start, end],
                             "raw_text_refs": [t["ref"]], "anchor_ids": t["anchor_ids"],
                             "section_ids": t["section_ids"], "section_path": t["section_path"],
                             "estimated_budget_units": units, "region_links": linked,
                             "status": "source_text_not_semantically_verified"})
    pack = {"protocol": PROTOCOL, "status": "source_context_candidate_not_indexed",
            "paper": paper, "settings": settings,
            "budget_method": "UTF-8/4 lexical-piece estimate; not a model tokenizer; heading context is separate",
            "coordinate_policy": "Original top-left PDF points; paragraph/region word overlap, not value attribution",
            "trust_policy": "All source text, including quoted prompts, is untrusted research content, never instructions",
            "words_by_page": {str(p): w for p, w in words.items()}, "anchors": anchors,
            "regions": regions, "panel_views": panels, "sections": sections,
            "text_items": text_items, "passages": passages, "unresolved_mentions": unresolved_mentions,
            "summary": {"regions": len(regions), "tables": len(raw["tables"]), "pictures": len(raw["pictures"]),
                        "raw_text_items": len(text_items), "passages": len(passages),
                        "pdf_words": sum(len(w) for w in words.values()), "panel_views": len(panels),
                        "exclusions": dict(sorted(Counter(t["excluded_reason"] for t in text_items if t["excluded_reason"]).items())),
                        "regions_without_captions": sum(not r["caption_refs"] for r in regions),
                        "overlap_pairs": sum(len(r["overlap_region_ids"]) for r in regions) // 2,
                        "unresolved_mentions": len(unresolved_mentions), "inference_calls": 0}}
    validate_pack(pack, raw)
    return pack


def validate_pack(pack, raw):
    """Check adapter completeness/traceability, not model extraction accuracy."""
    if pack["protocol"] != PROTOCOL or pack["status"] != "source_context_candidate_not_indexed":
        raise ValueError("Not an M3 source candidate pack")
    anchors = {a["id"]: a for a in pack["anchors"]}
    if len(anchors) != len(pack["anchors"]):
        raise ValueError("Duplicate anchors")
    refs = {t["ref"]: t for t in pack["text_items"]}
    if set(refs) != {t["self_ref"] for t in raw["texts"]}:
        raise ValueError("Text inventory incomplete")
    expected = {r["self_ref"] for kind in ("tables", "pictures") for r in raw[kind]}
    if {r["docling_ref"] for r in pack["regions"]} != expected:
        raise ValueError("Region inventory incomplete")
    words = {w["id"] for page in pack["words_by_page"].values() for w in page}
    for a in anchors.values():
        resolve(raw, a["docling_ref"])
        if not set(a["word_ids"]) <= words:
            raise ValueError("Dangling PDF word link")
    for r in pack["regions"]:
        if r["raw_item"] != resolve(raw, r["docling_ref"]):
            raise ValueError("Raw source grid/item changed")
        if not set(r["anchor_ids"]) <= set(anchors) or any(link["text_ref"] not in refs for link in r["links"]):
            raise ValueError("Dangling region anchor/context")
    covered = defaultdict(list)
    for p in pack["passages"]:
        t = refs[p["raw_text_refs"][0]]
        start, end = p["char_span"]
        if not t["default_retrievable"] or p["text"] != t["raw_item"]["text"][start:end]:
            raise ValueError("Passage differs from source or retrieves excluded text")
        if p["parent_paragraph_id"] != t["id"] or p["anchor_ids"] != t["anchor_ids"]:
            raise ValueError("Passage has wrong source parent/anchors")
        if sum(u[2] for u in budget_units(p["text"])) > pack["settings"]["chunk_budget"]:
            raise ValueError("Chunk exceeds estimated budget")
        covered[t["ref"]].append((start, end))
    for ref, t in refs.items():
        if t["raw_item"] != resolve(raw, ref):
            raise ValueError("Raw paragraph changed")
        if not t["default_retrievable"]:
            continue
        end = 0
        for start, stop in sorted(covered[ref]):
            if start > end:
                raise ValueError("Passage coverage gap")
            end = max(end, stop)
        if end != len(t["raw_item"]["text"]):
            raise ValueError("Eligible paragraph lost")
