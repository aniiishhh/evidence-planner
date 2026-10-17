"""Canonical source-linked records and bounded search inputs for the M6 pilot."""

from collections import defaultdict
from decimal import Decimal

from evidence_planner.revamp.source_adapter import digest, split_paragraph

PROTOCOL = "evidence-published-pilot-v1"
REPRESENTATION = "source-context-rows-series-v1"


def rid(kind, original):
    return f"{kind}:{original}"


def numeric_group(region_id, block, column, header, unit):
    return digest([region_id, block, column, header, unit])


def build_records(packs, tables, figures):
    records, representations, edges = {}, [], set()
    text_ids = {}

    def put(kind, original, paper_id, data, *, parents=(), anchors=()):
        key = rid(kind, original)
        row = {"id": key, "kind": kind, "paper_id": paper_id, "parent_ids": sorted(set(parents)),
               "anchor_ids": sorted(set(anchors)), "data": data}
        if key in records and records[key] != row:
            raise ValueError(f"Conflicting canonical ID: {key}")
        records[key] = row
        return key

    def link(left, relation, right, status):
        edges.add((left, relation, right, status))

    def vector(parent, text, label, paper, *, extra_refs=()):
        if not text.strip():
            return
        # Prefix/metadata are part of the bounded input; no truncation or summarization.
        for i, (start, end, _) in enumerate(split_paragraph(text, 512, 32)):
            content = text[start:end]
            representations.append({"id": f"search:{parent}:{i}", "parent_id": parent, "paper_id": paper,
                "label": label, "content": content, "char_span": [start, end], "representation": REPRESENTATION,
                "record_refs": sorted(set([parent, *extra_refs])), "content_sha256": digest(content)})

    titles = {p["paper"]["paper_id"]: p["paper"]["title"] for p in packs}
    for pack in packs:
        pid, paper = pack["paper"]["paper_id"], pack["paper"]
        pkey = put("paper", pid, pid, paper)
        for page, words in pack["words_by_page"].items():
            put("source_page", f"{pid}:{page}", pid, {"page": int(page), "words": words}, parents=[pkey])
        for a in pack["anchors"]:
            put("anchor", a["id"], pid, a, parents=[pkey, rid("source_page", f"{pid}:{a['page']}")])
        for section in pack["sections"]:
            put("section", section["id"], pid, section, parents=[pkey])
        for r in pack["regions"]:
            key = put("region", r["id"], pid, r, parents=[pkey], anchors=[rid("anchor", a) for a in r["anchor_ids"]])
            for other in r["overlap_region_ids"]:
                link(key, "overlapping_detection", rid("region", other), "duplicate_identity_unresolved")
        for item in pack["text_items"]:
            key = put("source_text", item["id"], pid, item, parents=[pkey],
                      anchors=[rid("anchor", a) for a in item["anchor_ids"]])
            text_ids[(pid, item["ref"])] = key
        for passage in pack["passages"]:
            parent = rid("source_text", passage["parent_paragraph_id"])
            key = put("passage", passage["id"], pid, passage,
                      parents=[parent, *[rid("section", s) for s in passage["section_ids"]]],
                      anchors=[rid("anchor", a) for a in passage["anchor_ids"]])
            for relation in passage["region_links"]:
                link(key, relation["relation"], rid("region", relation["region_id"]),
                     "ambiguous_candidate" if relation.get("ambiguous") else "document_source_link")
            text = passage["text"]
            # Retain contacts in RocksDB, but do not spend embeddings on email-only front matter.
            words = text.split()
            contact_only = bool(words) and all("@" in w or w.startswith(("http://", "https://")) for w in words)
            if text.strip() and not contact_only:
                content = f"{paper['title']}\nSection: {' / '.join(passage['section_path'])}\n{text}"
                vector(key, content, "passage", pid)
        for r in pack["regions"]:
            for relation in r["links"]:
                target = text_ids.get((pid, relation["text_ref"]))
                if target:
                    link(rid("region", r["id"]), relation["relation"], target,
                         "ambiguous_candidate" if relation.get("ambiguous") else "document_source_link")

    def bundle(result):
        data = result["context_bundle"]
        region = rid("region", result["region_id"])
        key = put("context_bundle", data["id"], result["paper_id"], data, parents=[region])
        for p in data["passages"]:
            source = text_ids.get((result["paper_id"], p["source_ref"]))
            if source is None:
                raise ValueError("Context passage missing from pinned source text")
            link(key, p["relation"], source, "ambiguous_candidate" if p.get("ambiguous") else "document_source_link")
        return key

    for result in tables:
        pid, region_id = result["paper_id"], result["region_id"]
        region, context = rid("region", region_id), bundle(result)
        put("table_extraction", region_id, pid, result, parents=[region, context])
        rows = defaultdict(list)
        for cell in result["cells"]:
            rowkey = rid("row", cell["row_id"])
            # Row records are created below; foreign keys are verified after graph assembly.
            put("cell", cell["id"], pid, cell, parents=[region, rowkey])
            rows[cell["row_id"]].append(cell)
        accepted = {c["id"]: c for c in result["accepted"]}
        for original, cells in rows.items():
            first = cells[0]
            config = [{"header": c["header"]["text"], "value": c["source"]["text"]}
                      for c in cells if c["role"] == "configuration"]
            cfg = put("configuration", original, pid, {"label": first["row_label"]["text"],
                "fields": config, "scope": "source_row_only_no_cross_paper_identity"}, parents=[region])
            row = put("row", original, pid, {"original_id": original, "label": first["row_label"]["text"],
                "block": first["block"], "group": first["group"], "cell_ids": [rid("cell", c["id"]) for c in cells]},
                parents=[region, cfg, context])
            values = []
            for c in cells:
                if c["id"] not in accepted:
                    continue
                fact = accepted[c["id"]]
                value = fact["value"]
                metric = put("metric", digest([region_id, fact["block"], fact["column"], fact["header"], value["unit"]]),
                    pid, {"source_header": fact["header"], "candidate_name": fact["metric"], "unit": value["unit"],
                          "direction": fact["direction"], "semantic_status": "source_local_candidate"}, parents=[region])
                context_id = None
                if fact.get("context"):
                    context_id = put("context", f"{region_id}:{fact['context']['id']}", pid,
                                     fact["context"], parents=[region, context])
                eligible = (value["kind"] == "printed" and value["unit"] is not None and
                            not fact.get("unit_issue") and not fact.get("configuration_issues"))
                data = {"source_kind": "table_cell", "value": value, "source": fact["source"],
                    "source_fact": fact, "source_numeric_eligible": eligible, "comparison_verified": False,
                    "numeric_scope": "source_column_only_not_scientific_comparability",
                    "group_id": numeric_group(region_id, fact["block"], fact["column"], fact["header"]["text"], value["unit"]),
                    "region_id": region, "row_id": row, "metric_id": metric, "configuration_id": cfg,
                    "context_id": context_id, "source_identity": digest([pid, sorted(fact["source"]["word_ids"])])}
                put("measurement", fact["id"], pid, data,
                    parents=[rid("cell", fact["id"]), row, metric, cfg, *([context_id] if context_id else [])])
                values.append(f"{fact['header']['text']}: {value['raw_token']}" +
                              (" [unit unestablished]" if value["unit"] is None else ""))
            if values:
                fields = "; ".join(f"{v['header']}: {v['value']}" for v in config)
                text = f"{titles[pid]}\nTable row: {first['row_label']['text']}\nGroup: {first['group']['text']}\n"
                text += (fields+"\n" if fields else "") + "\n".join(values)
                vector(row, text, "table_row", pid, extra_refs=[region, context])

    for result in figures:
        pid, region = result["paper_id"], rid("region", result["region_id"])
        context = bundle(result)
        figure = put("figure", result["region_id"], pid, result, parents=[region, context])
        if result.get("search_description"):
            vector(figure, result["search_description"], "figure", pid, extra_refs=[region, context])
        for kind, source_name in (("panel", "panels"), ("axis", "axes"), ("series", "series"), ("figure_node", "nodes")):
            for item in result.get(source_name, []):
                parents = [figure]
                if item.get("panel_id"):
                    parents.append(rid("panel", f"{result['region_id']}:{item['panel_id']}"))
                if kind == "series":
                    parents.extend(rid("axis", f"{result['region_id']}:{item[side]}") for side in ("x_axis_id", "y_axis_id"))
                key = put(kind, f"{result['region_id']}:{item['id']}", pid, item, parents=parents)
                if kind == "series" and item["label_status"] == "pdf_word_grounded":
                    # Native labels only. No unreviewed model trend, point estimate or OCR in vectors.
                    text = f"{titles[pid]}\nChart series: {item['label']}"
                    vector(key, text, "chart_series", pid, extra_refs=[figure, region])
        for i, edge in enumerate(result.get("edges", [])):
            put("figure_edge", f"{result['region_id']}:{i}", pid, edge, parents=[figure,
                rid("figure_node", f"{result['region_id']}:{edge['from_node']}"),
                rid("figure_node", f"{result['region_id']}:{edge['to_node']}")])
        for point in result.get("points", []):
            series = rid("series", f"{result['region_id']}:{point['series_id']}")
            put("point", point["id"], pid, point, parents=[figure, series])
            # Printed word identity alone does not verify series/category attribution across charts.
            put("measurement", point["id"], pid, {"source_kind": "chart_point", "value": point["value"],
                "source": point["source"], "source_numeric_eligible": False, "comparison_verified": False,
                "execution_readiness": "chart_attribution_pending", "region_id": region,
                "source_identity": digest([pid, sorted(point["source"]["word_ids"])])},
                parents=[rid("point", point["id"]), series])

    for left, relation, right, status in sorted(edges):
        pid = records[left]["paper_id"]
        put("link", digest([left, relation, right, status]), pid,
            {"from_id": left, "relation": relation, "to_id": right, "support_status": status}, parents=[left, right])
    # Preserve exact duplicate source claims but exclude ambiguous double claims from numerical access.
    claims = defaultdict(list)
    for r in records.values():
        if r["kind"] == "measurement":
            claims[r["data"]["source_identity"]].append(r)
    for members in claims.values():
        if len(members) > 1:
            for r in members:
                r["data"]["source_numeric_eligible"] = False
                r["data"]["duplicate_source_claim_ids"] = sorted(x["id"] for x in members)
    canonical = sorted(records.values(), key=lambda r: r["id"])
    reps = sorted(representations, key=lambda r: r["id"])
    validate_records(canonical, reps)
    return canonical, reps


def validate_records(records, representations):
    registry = {r["id"]: r for r in records}
    if len(registry) != len(records) or len({r["id"] for r in representations}) != len(representations):
        raise ValueError("Duplicate canonical/search record IDs")
    source_words = defaultdict(set)
    for r in records:
        if r["kind"] == "source_page":
            source_words[r["paper_id"]].update(w["id"] for w in r["data"]["words"])
    for r in records:
        if rid("paper", r["paper_id"]) not in registry:
            raise ValueError("Missing paper")
        for key in r["parent_ids"] + r["anchor_ids"]:
            if key not in registry or registry[key]["paper_id"] != r["paper_id"]:
                raise ValueError(f"Dangling or cross-paper reference: {key}")
        # Historical payloads retain their original local IDs. Canonical joins use parent_ids;
        # measurement data below explicitly carries globally namespaced join IDs.
        for field in (("region_id", "row_id", "metric_id", "configuration_id", "context_id") if r["kind"] == "measurement" else ()):
            key = r["data"].get(field)
            if key and (key not in registry or registry[key]["paper_id"] != r["paper_id"]):
                raise ValueError(f"Dangling named entity reference: {key}")
        for key in r["data"].get("cell_ids", []):
            if key not in registry or registry[key]["kind"] != "cell" or registry[key]["paper_id"] != r["paper_id"]:
                raise ValueError("Dangling row-to-cell reference")
        if r["kind"] == "measurement" and r["data"]["source_numeric_eligible"]:
            v = r["data"]["value"]
            if v["kind"] != "printed" or not v["unit"] or not Decimal(v["raw_decimal"]).is_finite():
                raise ValueError("Unsafe measurement in numerical population")
        if r["kind"] in {"measurement", "cell"}:
            if set(r["data"]["source"]["word_ids"]) - source_words[r["paper_id"]]:
                raise ValueError("Source word does not belong to the pinned paper")
    for r in representations:
        if not r["content"].strip() or digest(r["content"]) != r["content_sha256"]:
            raise ValueError("Changed/empty embedding input")
        for key in r["record_refs"]:
            if key not in registry or registry[key]["paper_id"] != r["paper_id"]:
                raise ValueError("Dangling vector-to-record reference")
