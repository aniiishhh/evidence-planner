"""Source-column/row catalog, independent of QA and numerical-index eligibility."""

import re
from collections import defaultdict

from evidence_planner.revamp import attribute_access, cost_features
from evidence_planner.revamp.source_adapter import digest
from evidence_planner.revamp.source_context import SourceContext
from evidence_planner.revamp.source_quantities import effective_unit as effective_unit
from evidence_planner.revamp.unit_semantics import literal_unit as literal_unit


def source_column(region, block, column):
    return "native:" + digest([region, block, column])[:24]


def template_text(text):
    """Source section labels, not model/topic-specific keywords in ordinary prose."""
    section = text.split("\nSection: ", 1)[1].split("\n", 1)[0] if "\nSection: " in text else ""
    return bool(re.search(r"\b(prompt|prompts|bibliography|references)\b", section, re.I))


class NativeCatalog:
    def __init__(self, store, papers):
        self.papers = papers
        self.source_context = SourceContext(store.records("source_text"))
        self.rows = {r["id"]: r for r in store.records("row")}
        self.configs = {r["id"]: r for r in store.records("configuration")}
        self.cells = {r["id"]: r for r in store.records("cell")}
        self.row_cells = defaultdict(list)
        self.facts = {r["id"]: r for r in store.records("measurement") if r["data"].get("source_fact")}
        self.columns = {}
        self.by_record = {}
        self.row_columns = defaultdict(set)
        self.regions = {r["id"]: r for r in store.records("region")}
        self.chart_metadata = {}
        for record in store.records("chart_relation"):
            data = record["data"]
            relation = data["relation"]
            entry = self.chart_metadata.setdefault(data["region_id"], {"panels": {}, "series": set()})
            entry["panels"].setdefault(relation["panel"]["text"], set()).add(relation["category"]["text"])
            entry["series"].update(relation[k]["text"] for k in ("left_series", "right_series"))
        self.chart_metadata = {rid: {"panels": {p: sorted(c) for p, c in data["panels"].items()},
            "series": sorted(data["series"]), "qualitative_relations": True, "exact_scalar_values": False}
            for rid, data in self.chart_metadata.items()}
        self.extraction = {
            r["data"]["region_id"]: {
                "status": r["data"].get("status", "unknown"),
                "errors": r["data"].get("quality", {}).get("errors", []),
            }
            for r in store.records("table_extraction")
        }
        self.context = {}
        for r in store.records("context_bundle"):
            region = next(p for p in r["parent_ids"] if p.startswith("region:"))
            # All entries retain their source-link status; ambiguity is never erased.
            self.context[region] = [
                {"text": p["text"], "relation": p["relation"], "ambiguous": p.get("ambiguous", False)}
                for p in r["data"]["passages"]
            ]
        for r in self.cells.values():
            c = r["data"]
            self.row_cells[next(p for p in r["parent_ids"] if p.startswith("row:"))].append(c)
            region = next(p for p in r["parent_ids"] if p.startswith("region:"))
            gid = source_column(region, c["block"], c["column"])
            g = self.columns.setdefault(
                gid,
                {
                    "id": gid,
                    "paper_id": r["paper_id"],
                    "region_id": region,
                    "block": c["block"],
                    "column": c["column"],
                    "header": c["header"]["text"],
                    "headers": set(),
                    "metrics": set(),
                    "record_ids": [],
                    "rows": {},
                    "units": set(),
                    "caption": self.regions[region]["data"]["original_caption"],
                    "relation": "native",
                    "section": c["group"]["text"],
                    "datatype": "text",
                    "ordered": False,
                },
            )
            g["headers"].add(c["header"]["text"])
            g["rows"][next(p for p in r["parent_ids"] if p.startswith("row:"))] = r["id"]
            self.by_record[r["id"]] = gid
        # A source measurement is authoritative; raw text cells never become numbers by guessing.
        for r in self.facts.values():
            d = r["data"]
            f = d["source_fact"]
            gid = source_column(d["region_id"], f["block"], f["column"])
            if gid not in self.columns:
                continue
            g = self.columns[gid]
            g["datatype"] = "number"
            g["metrics"].add(f.get("metric") or "")
            g["record_ids"].append(r["id"])
            g["rows"][d["row_id"]] = r["id"]
            self.by_record[r["id"]] = gid
            unit, status = effective_unit(f)
            if unit:
                g["units"].add(unit)
            self.row_columns[d["row_id"]].add(gid)
        for gid, g in self.columns.items():
            if g["datatype"] == "text":
                g["record_ids"] = list(g["rows"].values())
            g["record_ids"] = sorted(g["record_ids"])
            g["count"] = len(g["record_ids"])
            g["header"] = " / ".join(sorted(g["headers"]))
            g["metric"] = " / ".join(sorted(g["metrics"]))
            g["unit"] = next(iter(g["units"])) if len(g["units"]) == 1 else None
            g["ordered"] = g["datatype"] == "number" and any(
                self.facts[k]["data"]["value"]["kind"] == "printed" for k in g["record_ids"]
            )
            g["row_labels"] = [self.rows[r]["data"]["label"] for r in g["rows"]]
            g["parent_count"] = g["count"]
            g["excluded_counts"] = {"missing": 0, "ineligible": 0}
            for k in g["record_ids"]:
                if k in self.facts and self.facts[k]["data"]["value"]["kind"] == "missing":
                    g["excluded_counts"]["missing"] += 1
                elif k in self.facts:
                    fact = self.facts[k]['data']['source_fact']
                    unit, status = effective_unit(fact)
                    if unit is None or 'conflict' in status or fact.get('configuration_issues'):
                        g['excluded_counts']['ineligible'] += 1
        self.aliases = {f"c{i}": gid for i, gid in enumerate(sorted(self.columns))}
        self.row_aliases = {f"r{i}": rid for i, rid in enumerate(sorted(self.rows))}
        self.column_alias = {v: k for k, v in self.aliases.items()}
        self.row_alias = {v: k for k, v in self.row_aliases.items()}
        attribute_access.load(self, store)
        cost_features.attach(self, store)

    def row_data(self, rid):
        row = self.rows[rid]
        config = self.configs.get("configuration:" + rid.removeprefix("row:"), {"data": {"fields": []}})[
            "data"
        ]
        return {
            "label": row["data"]["label"],
            "group": row["data"]["group"]["text"],
            "fields": config["fields"],
        }

    def field(self, rid, name):
        d = self.row_data(rid)
        if name == "row":
            return d["label"]
        if name == "row_group":
            return d["group"] or None
        if name == "configuration":
            return rid
        if name.startswith("field:"):
            vals = [f["value"] for f in d["fields"] if f["header"].casefold() == name[6:].casefold()]
            return (
                vals[0]
                if len(vals) == 1
                and vals[0].strip().casefold() not in {"-", "—", "n/a", "na", "unknown", "not reported"}
                else None
            )
        if name == "model_size":
            sizes = []
            fields = [
                *d["fields"],
                *[
                    {"header": c["header"]["text"], "value": c["source"]["text"]}
                    for c in self.row_cells[rid]
                    if "source" in c
                ],
            ]
            for field in fields:
                header, value = field["header"], field["value"]
                if not re.search(r"\b(size|parameters?|params?)\b", header, re.I) or re.search(
                    r"\b(training|data|sample|context|batch)\b", header, re.I
                ):
                    continue
                scale = re.search(r"\(\s*([BM])\s*\)", header)
                if scale and re.fullmatch(r"\d+(?:\.\d+)?", value.strip()):
                    value = value.strip() + scale[1]
                sizes.append(value)
            text = " ".join(sizes) if sizes else d["label"]
            found = list(dict.fromkeys(re.findall(r"(?<![\w.])\d+(?:\.\d+)?\s*[BM]\b", text, re.I)))
        elif name == "backbone":
            text = d["label"] + " " + " ".join(f["value"] for f in d["fields"])
            found = list(
                dict.fromkeys(
                    re.findall(
                        r"\b(?:gpt|gemini|claude|qwen|qwq|llama|deepseek|mistral|phi)[\w.\-]*", text, re.I
                    )
                )
            )
        else:
            raise ValueError("Unknown source projection")
        return found[0] if len(found) == 1 else None

    def wire(self, regions=None):
        columns = []
        rows = {}
        contexts = {}
        for alias, gid in self.aliases.items():
            g = self.columns[gid]
            if regions is not None and g["region_id"] not in regions:
                continue
            # Numerical values are deliberately absent from the compiler catalog.
            columns.append(
                {
                    "id": alias,
                    "paper": g["paper_id"],
                    "region": g["region_id"],
                    "header": g["header"],
                    "metric": g["metric"],
                    "section": g["section"],
                    "unit": g["unit"],
                    "datatype": g["datatype"],
                    "extraction": self.extraction.get(g["region_id"].removeprefix("region:"), {}),
                    "continuation_of": self.regions[g["region_id"]]["data"].get("continuation_of"),
                    "caption": g["caption"],
                    "rows": [self.row_alias[r] for r in g["rows"]],
                }
            )
            contexts[g["region_id"]] = [
                p
                for p in self.context.get(g["region_id"], [])
                if not p["ambiguous"] and p["relation"] != "same_page"
            ][:4]
            for rid in g["rows"]:
                rows[self.row_alias[rid]] = self.row_data(rid)
        return {"papers": self.papers, "columns": columns, "rows": rows, "contexts": contexts,
                "attributes": attribute_access.wire(self, {self.row_aliases[r] for r in rows})}
