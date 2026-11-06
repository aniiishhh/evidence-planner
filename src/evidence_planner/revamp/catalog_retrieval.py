"""Bounded BM25 metadata retrieval before model-based source selection.

This index locates schemas, not answer values. A shortlist is never proof of an
exhaustive scientific population. No embedding requests or QA references enter it.
"""

import json
import math
import re
from collections import Counter, OrderedDict, defaultdict
from time import perf_counter

from evidence_planner.revamp.scope_selection import bound_attributes, normalized
from evidence_planner.revamp.source_context import terms as source_terms

MAX_PAYLOAD_BYTES = 24000
INITIAL_LIMIT = 12
SEMANTIC_CACHE_SIZE = 32


def terms(text):
    """Keep compound names while also matching their ordinary word components."""
    tokens = source_terms(text)
    components = [part for token in tokens if "-" in token
                  for part in source_terms(token.replace("-", " "))]
    return tokens + components


def figure_metadata(records):
    """Expose existing structural labels for schema discovery, without chart values."""
    result = {}
    for record in records:
        data = record["data"]
        rid = data.get("region_id") or next(
            (parent for parent in record.get("parent_ids", []) if parent.startswith("region:")), None)
        if not rid:
            continue
        rid = rid if rid.startswith("region:") else "region:" + rid
        result[rid] = {
            "axes": [{key: axis[key] for key in ("label", "side", "scale") if key in axis}
                     for axis in data.get("axes", []) if axis.get("label")],
            "legend_labels": list(dict.fromkeys(item["label"] for item in data.get("series", [])
                                                if item.get("label"))),
        }
    return result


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
            chart = dict(catalog.chart_metadata.get(rid, {}))
            chart.update(getattr(catalog, "figure_metadata", {}).get(rid, {}))
            if chart:
                region["chart_metadata"] = chart
        return cls(catalog, regions)

    def __init__(self, catalog, regions):
        self.regions = regions
        self.papers = catalog.papers
        self.attributes = bound_attributes(catalog)
        self.states = getattr(catalog, "attribute_states", {})
        self.semantic_resolver = getattr(catalog, "catalog_resolver", None)
        self.semantic_cache = OrderedDict()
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
        self.row_text = row_text
        self.families = {}
        for rid in regions:
            root, seen = rid, set()
            while regions[root].get("continuation_of") in regions and root not in seen:
                seen.add(root)
                root = regions[root]["continuation_of"]
            self.families.setdefault(root, []).append(rid)
        self.family = {rid: sorted(members) for members in self.families.values() for rid in members}

    def retrieve(self, question, hinted=(), *, round_number=0, coverage_papers=(), previous_regions=()):
        if round_number not in (0, 1):
            raise ValueError("Catalog discovery permits one initial round and one expansion")
        start = perf_counter()
        allowed = {r for r, d in self.regions.items()
                   if (not hinted or d["paper"] in hinted)
                   and (not coverage_papers or d["paper"] in coverage_papers)}
        scores = defaultdict(float)
        query_terms = set(terms(question))
        matched = defaultdict(set)
        for term in query_terms:
            posting = self.postings.get(term, {})
            idf = math.log(1 + (len(self.regions) - len(posting) + .5) / (len(posting) + .5))
            for rid, frequency in posting.items():
                if rid in allowed:
                    length = self.lengths[rid] / max(1, self.average)
                    scores[rid] += idf * frequency * 2.2 / (frequency + 1.2 * (.25 + .75 * length))
                    matched[rid].add(term)
        # For structural requests, the requested field is a stronger location
        # signal than incidental words in a paper title or unrelated caption.
        wants_legend = bool(re.search(r"\b(legend|series)\b", question, re.I))
        wants_axes = bool(re.search(r"\b(axes|axis)\b", question, re.I))
        if wants_legend or wants_axes:
            for rid in allowed:
                chart = self.regions[rid].get("chart_metadata", {})
                labels = chart.get("legend_labels", []) + chart.get("series", []) if wants_legend else [
                    axis["label"] for axis in chart.get("axes", []) if axis.get("label")]
                overlap = query_terms.intersection(terms(" ".join(labels)))
                scores[rid] += sum(2 * math.log(1 + len(self.regions) / max(1, len(self.postings[term])))
                                   for term in overlap)
        lexical_coverage = max((len(v) for v in matched.values()), default=0) / max(1, len(query_terms))
        # A named method is a useful ranking cue without imposing a reporting
        # restriction merely because its name is also a benchmark name.
        question_name = " " + normalized(question) + " "
        named = {pid for pid, p in self.papers.items()
                 if " " + normalized(p["short_name"]) + " " in question_name}
        for rid in allowed:
            if self.regions[rid]["paper"] in named:
                scores[rid] += 8
        ranked = sorted(allowed, key=lambda rid: (-scores[rid], rid))
        lexical_ms = (perf_counter() - start) * 1000
        semantic = {"status": "not_needed"}
        if allowed and (round_number or lexical_coverage < .6):
            key = (question, tuple(sorted({self.regions[r]["paper"] for r in allowed})))
            cached = key in self.semantic_cache
            if cached:
                found = self.semantic_cache[key]
                self.semantic_cache.move_to_end(key)
            elif self.semantic_resolver:
                found = self.semantic_resolver(question, list(key[1]))
                self.semantic_cache[key] = found
                if len(self.semantic_cache) > SEMANTIC_CACHE_SIZE:
                    self.semantic_cache.popitem(last=False)
            else:
                found = {"regions": [], "papers": [], "info": {"status": "not_configured"}}
            semantic = {**found.get("info", {}), "cached": cached}
            if cached:
                semantic["cached_origin_ms"] = semantic.get("elapsed_ms", 0)
                semantic["elapsed_ms"] = 0
            semantic_regions = list(dict.fromkeys(r for r in found.get("regions", []) if r in allowed))
            semantic_papers = list(dict.fromkeys(found.get("papers", [])))
            fused = defaultdict(float)
            for rank, rid in enumerate(r for r in ranked if scores[r] > 0):
                fused[rid] += 1 / (60 + rank)
            for rank, rid in enumerate(semantic_regions):
                fused[rid] += 1 / (60 + rank)
            paper_rank = {pid: rank for rank, pid in enumerate(semantic_papers)}
            for rid in allowed:
                if self.regions[rid]["paper"] in paper_rank:
                    fused[rid] += .25 / (60 + paper_rank[self.regions[rid]["paper"]])
            ranked.sort(key=lambda rid: (-fused[rid], -scores[rid], rid))
        previous = set(previous_regions) & allowed
        ranked.sort(key=lambda rid: rid not in previous)
        # Expansion is governed by actual metadata bytes and required scope,
        # rather than assuming a second fixed top-k can cover every paper.
        limit = INITIAL_LIMIT if round_number == 0 else len(allowed)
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
        info = {"method": "indexed_bm25_and_semantic" if semantic.get("status") == "ok" else "indexed_bm25_metadata", "round": round_number + 1,
                "total_regions": len(self.regions), "eligible_regions": len(allowed),
                "offered_regions": len(regions), "payload_bytes": size(payload),
                "max_payload_bytes": MAX_PAYLOAD_BYTES, "candidate_catalog_complete": set(regions) == allowed,
                "omitted_regions": len(allowed - regions.keys()),
                "expansion_policy": "initial_shortlist" if round_number == 0 else "scope_and_byte_budget",
                "coverage_papers": list(coverage_papers),
                "lexical_coverage": lexical_coverage, "lexical_ms": lexical_ms, "semantic_fallback": semantic,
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
        labels = sorted(self.row_text.get(rid, ()),
                        key=lambda text: (-len(query_terms.intersection(terms(text))), text))
        matches = [text[:120] for text in labels if query_terms.intersection(terms(text))][:4]
        if matches:
            out["matching_labels"] = matches
        out["metadata_truncated"] = len(region.get("caption", "")) > 700 or len(headers) > 16 or any(len(h) > 180 for h in headers[:16])
        for field in ("kind", "continuation_of"):
            if field in region:
                out[field] = region[field]
        if "chart_metadata" in region:
            chart = region["chart_metadata"]
            out["chart_metadata"] = {**chart, "panels": {
                p[:100]: categories[:20] for p, categories in list(chart.get("panels", {}).items())[:6]},
                "series": chart.get("series", [])[:12]}
        return out
