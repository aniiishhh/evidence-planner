"""Seeded fictional evidence using the published pilot's canonical record graph.

Generator truth is saved separately for evaluation; inference sees ordinary records.
No real paper claim, rendered PDF or VLM extraction is implied by these fixtures.
"""

import random
from decimal import Decimal

from evidence_planner.revamp.representations import build_records
from evidence_planner.revamp.source_adapter import digest

METRICS = (
    ("Success (%)", "percent", "higher"),
    ("Latency (ms)", "milliseconds", "lower"),
    ("Cost (USD)", "USD", "lower"),
    ("Steps", "steps", "lower"),
    ("Attempt count", "count", "lower"),
)
DOMAINS = ("shopping", "travel", "coding", "research", "forms", "social", "navigation")


def study(seed, index):
    """995 table measurements + five chart points, with related source entities."""
    rng = random.Random(f"{seed}:{index}")
    pid = f"mock-{seed}-{index:04}"
    tid, fid = pid + "-table-0", pid + "-picture-0"
    domain = DOMAINS[index % len(DOMAINS)]
    words = []

    def source(text):
        wid = f"{pid}:w{len(words)}"
        # Synthetic coordinate space: provenance is explicitly generated, never PDF.
        box = [0, len(words) * 2, max(1, len(text)), len(words) * 2 + 1]
        words.append({"id": wid, "text": text, "bbox_pdf_top_left": box, "synthetic": True})
        return {"text": text, "word_ids": [wid], "boxes": [box]}

    paper = {"paper_id": pid, "short_name": f"Fictional study {index}",
             "title": f"Fictional {domain} agent evaluation {index}", "abstract_url": "",
             "synthetic": True, "generator_seed": seed}
    anchors = [{"id": pid + ":a0", "page": 1, "synthetic": True},
               {"id": pid + ":a1", "page": 2, "synthetic": True}]
    regions = [{"id": rid, "original_caption": caption, "anchor_ids": [anchors[i]["id"]],
                "overlap_region_ids": [], "links": [], "synthetic": True}
               for i, (rid, caption) in enumerate(((tid, f"Fictional {domain} configurations under one evaluation protocol"),
                                                  (fid, "Fictional sample-size curve; approximate points")))]
    cells, accepted, truth = [], [], []
    header = [source(h) for h in ("Method", "Backbone", "Planning", "Memory", *[m[0] for m in METRICS])]
    for row in range(199):
        label = f"Agent-{row:03}"
        backbone = ("Cedar-7B", "Maple-14B", "Oak-32B", "Willow-8B")[row % 4]
        planning = ("hierarchical", "reactive", "search", "unknown")[row % 4]
        memory = ("none", "episodic", "retrieval")[row % 3]
        group = source(f"{domain} / protocol-{index % 3}")
        texts = [label, backbone, planning, memory]
        # Correlated outcomes, nonuniform ranges, missingness and tied values.
        ability = 18 + row % 4 * 13 + rng.randrange(30)
        values = [f"{min(99, ability + rng.randrange(10))}.{rng.randrange(100):02}",
                  str(200 + (row % 4 + 1) * 350 + rng.randrange(3000)),
                  f"{Decimal(rng.randrange(5, 500) * (row % 4 + 1)) / 1000:.3f}",
                  str(3 + rng.randrange(25)), str(1 + rng.randrange(5))]
        for col in range(5):
            if rng.random() < (0.12 if col == 2 else 0.025):
                values[col] = "n/a"
        texts.extend(values)
        sources = [source(t) for t in texts]
        fields = [{"header": header[c]["text"], "role": "label" if c == 0 else "configuration",
                   "source": sources[c]} for c in range(4)]
        rowid = f"{tid}:b0:r{row}"
        for col, src in enumerate(sources):
            cell = {"id": rowid + f":c{col}", "row_id": rowid, "block": 0, "row": row,
                    "column": col, "header": header[col], "row_label": sources[0], "group": group,
                    "fields": fields, "source": src, "context_id": None,
                    "role": "label" if col == 0 else "configuration" if col < 4 else "measurement",
                    "metric": None if col < 4 else METRICS[col - 4][0],
                    "direction": "unknown" if col < 4 else METRICS[col - 4][2]}
            cells.append(cell)
            if col < 4:
                continue
            unit = METRICS[col - 4][1]
            missing = src["text"] == "n/a"
            conflict = col == 5 and row % 71 == 0
            cell.update(value={"kind": "missing" if missing else "printed", "raw_token": src["text"],
                               "raw_decimal": None if missing else src["text"], "unit": unit,
                               "normalized_decimal": None if missing else src["text"], "normalized_unit": unit,
                               "missing_reason": "not_reported" if missing else None,
                               "uncertainty_token": None}, context=None,
                        unit_issue="header_unit_conflicts_with_value_or_model_unit" if conflict else None,
                        configuration_issues=[], status="generated_truth")
            accepted.append(cell)
            truth.append({"measurement_id": "measurement:" + cell["id"], "paper_id": pid,
                          "region_id": "region:" + tid, "row": label, "metric": header[col]["text"],
                          "value": None if missing else src["text"], "unit": unit, "conflict": conflict,
                          "backbone": backbone, "planning": planning, "memory": memory, "domain": domain})
    text_items, passages = [], []
    for j, (planning, memory) in enumerate((('hierarchical', 'episodic'), ('reactive', 'none'), ('search', 'retrieval'))):
        text = (f"Fictional {domain} study {index}, protocol {index % 3}. The {planning} controller uses {memory} memory. "
                f"Its tasks involve {('product comparisons', 'route booking', 'repository edits', 'document synthesis', 'field validation', 'message organization', 'page navigation')[index % 7]}. "
                "The table distinguishes backbones and configurations; unreported values remain unknown. "
                "This is generated evaluation data, not a scientific finding.")
        textid, ref = f"{pid}:text-{j}", f"#/texts/{j}"
        text_items.append({"id": textid, "ref": ref, "text": text, "anchor_ids": [anchors[0]["id"]]})
        passages.append({"id": f"{pid}:passage-{j}", "parent_paragraph_id": textid, "text": text,
                         "section_ids": [pid + ":methods"], "section_path": ["Generated methods"],
                         "anchor_ids": [anchors[0]["id"]], "region_links": [
                             {"region_id": tid, "relation": "explicit_reference", "ambiguous": False}]})
    pack = {"paper": paper, "words_by_page": {"1": words, "2": []}, "anchors": anchors,
            "regions": regions, "sections": [{"id": pid + ":methods", "title": "Generated methods"}],
            "text_items": text_items, "passages": passages}

    def bundle(rid):
        return {"id": rid + ":context", "paper_id": pid, "region_id": rid, "passages": [], "synthetic": True}

    table = {"region_id": tid, "paper_id": pid, "cells": cells, "accepted": accepted,
             "context_bundle": bundle(tid), "status": "generated_complete", "quality": {"errors": []}}
    figure = {"region_id": fid, "paper_id": pid, "status": "generated_approximate", "context_bundle": bundle(fid),
              "search_description": f"Fictional {domain} sample-size curve, study {index}. Larger training sets improve success before a plateau; generated approximate values.",
              "panels": [{"id": "panel"}],
              "axes": [{"id": "x", "panel_id": "panel", "label": "Training examples"},
                       {"id": "y", "panel_id": "panel", "label": "Success (%)"}],
              "series": [{"id": "series", "panel_id": "panel", "label": "Generated agent", "label_status": "pdf_word_grounded",
                          "x_axis_id": "x", "y_axis_id": "y", "synthetic": True}], "nodes": [], "edges": [], "points": []}
    for i in range(5):
        value = {"kind": "visual_estimate", "raw_decimal": str(30 + i * 8 + index % 5),
                 "raw_token": str(30 + i * 8 + index % 5), "unit": "percent", "estimate_error": "2"}
        figure["points"].append({"id": fid + f":point-{i}", "series_id": "series", "value": value,
                                 "x": str(100 * 2 ** i), "source": {"word_ids": [], "synthetic": True}})
    records, reps = build_records([pack], [table], [figure])
    # The common schema's historical label means source-grounded; explicitly override
    # generated provenance so no consumer mistakes this for an extracted real PDF.
    for r in records:
        r["data"]["synthetic"] = True
        if "label_status" in r["data"]:
            r["data"]["label_status"] = "generated_truth"
        if r["kind"] == "figure":
            for series in r["data"].get("series", []):
                series["label_status"] = "generated_truth"
    for rep in reps:
        rep["synthetic"] = True
    return records, reps, truth


def generate(size, seed):
    if size < 1000 or size % 1000:
        raise ValueError("Mock scale must be a positive multiple of 1,000 measurements")
    records, reps, truth = [], [], []
    for index in range(size // 1000):
        r, v, t = study(seed, index)
        records.extend(r)
        reps.extend(v)
        truth.extend(t)
    records.sort(key=lambda r: r["id"])
    reps.sort(key=lambda r: r["id"])
    return records, reps, truth


def identity(size, seed, code):
    return digest({"protocol": "revamp-fictional-evidence-v1", "measurements": size, "seed": seed, "code": code})
