"""Source-column/row catalog, independent of QA and numerical-index eligibility."""

import re
from collections import defaultdict

from evidence_planner.revamp.source_adapter import digest

UNIT_RULES = (
    ("milliseconds", r"\bmilliseconds?\b|\(\s*ms\s*\)"),
    ("seconds", r"\bseconds?\b|\(\s*s\s*\)"),
    ("minutes", r"\bminutes?\b|\(\s*min\s*\)"),
    ("percent", r"%|\bpercent(?:age)?\b"),
    ("USD", r"\$|\bUSD\b|\bdollars?\b"),
    ("steps", r"\bsteps\b|\(\s*step\s*\)"),
    ("ratio", r"\bratio\b|\bfraction\b"),
    ("count", r"#|\bcount\b|\bnumber of\b"),
)


def literal_unit(text):
    found = [unit for unit, pattern in UNIT_RULES if re.search(pattern, text, re.I)]
    if "steps" in found and "count" in found:
        found.remove("count")
    return found[0] if len(found) == 1 else None


def effective_unit(fact):
    """Prefer literal token/header/row units; preserve conflicting evidence as blocked."""
    header = literal_unit(fact["header"]["text"])
    row = literal_unit(fact["row_label"]["text"])
    raw = fact["value"].get("raw_token") or ""
    # Attached relative-change annotations have their own percent unit. They do not
    # change a primary steps/time/cost value into a percentage.
    main = re.match(
        r"^\s*\$?\s*[+−-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*(?:%|USD|milliseconds?|seconds?|minutes?|steps|ms\b)?",
        raw,
        re.I,
    )
    token = literal_unit(main.group() if main else "")
    candidates = {v for v in (header, row, token) if v}
    if len(candidates) > 1:
        return None, "conflicting_literal_units"
    if candidates:
        return candidates.pop(), "printed_source_unit"
    value = fact["value"].get("unit")
    if fact.get("unit_issue") == "header_unit_conflicts_with_value_or_model_unit":
        return None, "conflicting_declared_unit"
    return value, "stored_unit" if value else "unresolved_unit"


def source_column(region, block, column):
    return "native:" + digest([region, block, column])[:24]


def template_text(text):
    """Source section labels, not model/topic-specific keywords in ordinary prose."""
    section = text.split("\nSection: ", 1)[1].split("\n", 1)[0] if "\nSection: " in text else ""
    return bool(re.search(r"\b(prompt|prompts|bibliography|references)\b", section, re.I))


class NativeCatalog:
    def __init__(self, store, papers):
        self.papers = papers
        self.rows = {r["id"]: r for r in store.records("row")}
        self.configs = {r["id"]: r for r in store.records("configuration")}
        self.cells = {r["id"]: r for r in store.records("cell")}
        self.row_cells = defaultdict(list)
        self.facts = {r["id"]: r for r in store.records("measurement") if r["data"].get("source_fact")}
        self.columns = {}
        self.by_record = {}
        self.row_columns = defaultdict(set)
        self.regions = {r["id"]: r for r in store.records("region")}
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
        self.aliases = {f"c{i}": gid for i, gid in enumerate(sorted(self.columns))}
        self.row_aliases = {f"r{i}": rid for i, rid in enumerate(sorted(self.rows))}
        self.column_alias = {v: k for k, v in self.aliases.items()}
        self.row_alias = {v: k for k, v in self.row_aliases.items()}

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
        return {"papers": self.papers, "columns": columns, "rows": rows, "contexts": contexts}
