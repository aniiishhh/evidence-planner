"""Bounded BM25 metadata retrieval before model-based source selection.

This index locates schemas, not answer values. A shortlist is never proof of an
exhaustive scientific population. No embedding requests or QA references enter it.
"""

import json
import math
from collections import Counter, defaultdict
from time import perf_counter

from evidence_planner.revamp.scope_selection import bound_attributes, normalized
from evidence_planner.revamp.source_context import terms

MAX_PAYLOAD_BYTES = 24000
LIMITS = (12, 24)


def size(value):
    return len(json.dumps(value, ensure_ascii=False).encode())


class CatalogIndex:
    @classmethod
    def from_catalog(cls, catalog):
        regions = {}
        for group in catalog.columns.values():
            region = regions.setdefault(group["region_id"], {
                "paper": group["paper_id"], "caption": group["caption"], "headers": []})
            region["headers"].append(group["header"])
        for rid, record in catalog.regions.items():
            if rid not in regions:
                regions[rid] = {"paper": record["paper_id"], "caption": record["data"].get("original_caption", ""),
                                "headers": [], "kind": "figure" if "-picture-" in rid else "table"}
            region = regions[rid]
            if record["data"].get("continuation_of"):
                region["continuation_of"] = "region:" + record["data"]["continuation_of"]
            if rid in catalog.chart_metadata:
                region["chart_metadata"] = catalog.chart_metadata[rid]
        return cls(catalog, regions)

    def __init__(self, catalog, regions):
        self.regions = regions
        self.papers = catalog.papers
        self.attributes = bound_attributes(catalog)
        self.states = getattr(catalog, "attribute_states", {})
        self.postings = defaultdict(dict)
        self.lengths = {}
        row_text = defaultdict(set)
        for group in catalog.columns.values():
            for row in group["rows"]:
                data = catalog.row_data(row)
                row_text[group["region_id"]].add(data["label"])
                row_text[group["region_id"]].update(f["value"] for f in data["fields"])
        for rid, region in regions.items():
            paper = self.papers[region["paper"]]
            text = " ".join([paper["short_name"], paper.get("title", ""), region.get("caption", ""),
                             *region.get("headers", []), *sorted(row_text[rid]),
                             json.dumps(region.get("chart_metadata", {}))])
            counts = Counter(terms(text))
            self.lengths[rid] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term][rid] = count
        self.average = sum(self.lengths.values()) / max(1, len(regions))
        self.families = {}
        for rid in regions:
            root, seen = rid, set()
            while regions[root].get("continuation_of") in regions and root not in seen:
                seen.add(root)
                root = regions[root]["continuation_of"]
            self.families.setdefault(root, []).append(rid)
        self.family = {rid: sorted(members) for members in self.families.values() for rid in members}

    def retrieve(self, question, hinted=(), *, round_number=0):
        start = perf_counter()
        allowed = {r for r, d in self.regions.items() if not hinted or d["paper"] in hinted}
        scores = defaultdict(float)
        for term in set(terms(question)):
            posting = self.postings.get(term, {})
            idf = math.log(1 + (len(self.regions) - len(posting) + .5) / (len(posting) + .5))
            for rid, frequency in posting.items():
                if rid in allowed:
                    length = self.lengths[rid] / max(1, self.average)
                    scores[rid] += idf * frequency * 2.2 / (frequency + 1.2 * (.25 + .75 * length))
        # A named method is a useful ranking cue without imposing a reporting
        # restriction merely because its name is also a benchmark name.
        question_name = " " + normalized(question) + " "
        named = {pid for pid, p in self.papers.items()
                 if " " + normalized(p["short_name"]) + " " in question_name}
        for rid in allowed:
            if self.regions[rid]["paper"] in named:
                scores[rid] += 8
        ranked = sorted(allowed, key=lambda rid: (-scores[rid], rid))
        limit = LIMITS[round_number]
        regions, papers = {}, {}
        for rid in ranked:
            family = [r for r in self.family[rid] if r in allowed]
            if rid in regions or len(set(regions).union(family)) > limit:
                continue
            additions = {r: self.compact(r, question) for r in family}
            trial = regions | additions
            trial_papers = {self.regions[r]["paper"]: self.papers[self.regions[r]["paper"]] for r in trial}
            if size({"papers": trial_papers, "source_regions": trial}) > MAX_PAYLOAD_BYTES - 5000:
                continue
            regions, papers = trial, trial_papers
        attrs = []
        query_terms = set(terms(question))
        candidates = sorted(
            (aid for aid, a in self.attributes.items() if a["paper_id"] in papers),
            key=lambda aid: (-len(query_terms.intersection(terms(self.attributes[aid]["data"]["name"]))), aid),
        )
        for aid in candidates[:16]:
            a = self.attributes[aid]
            item = {"id": aid, "paper": a["paper_id"], "name": a["data"]["name"][:500],
                    "bound_configurations": sum(v is not None for v in self.states[aid].values())}
            if size({"papers": papers, "source_regions": regions, "source_attributes": attrs + [item]}) <= MAX_PAYLOAD_BYTES:
                attrs.append(item)
        payload = {"papers": papers, "source_regions": regions, "source_attributes": attrs}
        info = {"method": "indexed_bm25_metadata", "round": round_number + 1,
                "total_regions": len(self.regions), "eligible_regions": len(allowed),
                "offered_regions": len(regions), "payload_bytes": size(payload),
                "max_payload_bytes": MAX_PAYLOAD_BYTES, "candidate_catalog_complete": set(regions) == allowed,
                "retrieval_ms": (perf_counter() - start) * 1000,
                "qualification": "Schema shortlist only; exact operations still require a defined source population."}
        return payload, info

    def compact(self, rid, question):
        region = self.regions[rid]
        query_terms = set(terms(question))
        headers = list(dict.fromkeys(region.get("headers", [])))
        headers.sort(key=lambda h: -len(query_terms.intersection(terms(h))))
        out = {"paper": region["paper"], "caption": region.get("caption", "")[:700],
               "headers": [h[:180] for h in headers[:16]], "header_count": len(headers)}
        for field in ("kind", "continuation_of"):
            if field in region:
                out[field] = region[field]
        if "chart_metadata" in region:
            chart = region["chart_metadata"]
            out["chart_metadata"] = {**chart, "panels": {
                p[:100]: categories[:20] for p, categories in list(chart.get("panels", {}).items())[:6]},
                "series": chart.get("series", [])[:12]}
        return out
