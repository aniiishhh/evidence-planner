"""Verified source-generation resources for the active engine, independent of PilotAPI."""

import hashlib
import json
import threading
from collections import Counter
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode

import httpx
import numpy as np

from evidence_planner.revamp.access import Reads
from evidence_planner.revamp.embeddings import embed_query
from evidence_planner.revamp.native_catalog import NativeCatalog, effective_unit, template_text
from evidence_planner.revamp.native_index import NativeIndex
from evidence_planner.revamp.publication import verify_generation
from evidence_planner.revamp.semantic_review import reviewed_synthesis
from evidence_planner.revamp.store import EvidenceStore
from evidence_planner.vectors import VectorStore

QUALIFICATION = (
    "Exactness concerns stored source values and exact vector rankings. "
    "Source attribution/completeness and model interpretation remain qualified. "
    "Chart estimates are excluded from numerical execution."
)
EXAMPLES = [
    ("Numbers", "What latency does WebSight report for its own 7B model on the Showdown/Clicks benchmark?"),
    ("Methods", "How does WALT discover and construct reusable tools?"),
    (
        "Aggregation",
        "What is the total cost across the four construction stages in AutoWebWorld's stage-cost breakdown?",
    ),
    (
        "Figures",
        "On which ToolQA categories does BAGEL perform worse than zero-shot despite a higher overall average?",
    ),
    (
        "Linked evidence",
        "Find AutoWebWorld passages about generation costs and show the linked measurements.",
    ),
    (
        "Grouping",
        "In WALT's Classifieds ablation, group configurations by backbone and give the unweighted mean success rate and contributing counts.",
    ),
    ("Comparisons", "In SteP's full MiniWoB++ comparison, on which tasks does SteP few-shot have a higher success rate than Flat few-shot?"),
]


class EvidenceResources:
    asset_directory = Path(__file__).parent / "web"

    def __init__(self, root, *, embedder=embed_query, synthesizer=reviewed_synthesis, verify=True, descriptor_path=None):
        self.root = Path(root).resolve()
        active = json.loads((self.root / "artifacts/revamp/active.json").read_text()) if descriptor_path is None else None
        self.descriptor = json.loads((self.root / (descriptor_path or active["descriptor"])).read_text())
        if active and any(self.descriptor[k] != active[k] for k in ("generation_id", "manifest_sha256")):
            raise ValueError("Active evidence descriptor changed")
        if verify:
            verify_generation(self.descriptor)
        self.path = self.root / self.descriptor["path"]
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.embedder, self.synthesizer = embedder, synthesizer
        self.lock = threading.Lock()
        started = perf_counter()
        try:
            self.store = EvidenceStore(self.path / "rocksdb", generation_id=self.descriptor["generation_id"])
            self.vectors = VectorStore(self.path / "faiss")
            if self.vectors.manifest["source_generation"] != self.descriptor["generation_id"]:
                raise ValueError("Vector and canonical source generations differ")
            self.anchor = np.load(self.path / "compatibility-anchor.npy", allow_pickle=False)
            rd = Reads(self.store)
            self.papers = {}
            for oid in rd.posting("kind", "paper"):
                p = rd.get(oid)
                self.papers[p["paper_id"]] = {
                    k: p["data"][k] for k in ("short_name", "title", "abstract_url")
                }
            self.native = NativeCatalog(self.store, self.papers)
            self.native.context_resolver = self.compiler_context
            self.chart_fact_counts = Counter()
            for kind in ("chart_relation", "chart_relation_coverage"):
                for oid in rd.posting("kind", kind):
                    self.chart_fact_counts[rd.get(oid)["data"]["region_id"]] += 1
            self.native_index = NativeIndex(self.root, self.native, self.descriptor["generation_id"])
            self.template_vectors = {r["id"] for r in self.vectors.records if template_text(r["content"])}
            code_passages = {r["id"] for r in self.store.records("passage")
                             if "source_text:" + r["data"]["parent_paragraph_id"] in self.native.source_context.code_sources}
            self.template_vectors.update(r["id"] for r in self.vectors.records if r["parent_id"] in code_passages)
            self.vector_counts = Counter(r["paper_id"] for r in self.vectors.records)
            self.vector_label_counts = Counter((r["paper_id"], r["label"]) for r in self.vectors.records)
            self.region_sizes = {rid: len(rd.posting("region_id", rid)) for rid in self.native.regions}
            fanouts = {}
            for rep in self.vectors.records:
                regions = {r for r in rep.get("record_refs", []) if r.startswith("region:")}
                regions.update(
                    link["other_id"]
                    for link in rd.links(rep["parent_id"])
                    if link["support_status"] == "document_source_link"
                    and link["other_id"].startswith("region:")
                )
                fanouts.setdefault((rep["paper_id"], rep["label"]), []).append(
                    sum(self.region_sizes.get(r, 0) for r in regions)
                )
            self.join_priors = {k: sum(v) / len(v) for k, v in fanouts.items()}
            self.startup = {
                "catalog_ms": (perf_counter() - started) * 1000,
                "catalog_work": dict(rd.work),
                "note": "Verified source resources and native statistics loaded once; startup is separate from request/operator time.",
            }
        except BaseException:
            self.close()
            raise

    def compiler_context(self, question, paper_ids):
        """Plan exact passage retrieval for schema interpretation; charge it to resolution."""
        from evidence_planner.revamp.logical import RetrievalQuery

        started = perf_counter()
        lexical = self.native.source_context.search(question, paper_ids)
        try:
            vector, embedding = self.embedder(question, self.manifest["embedding_contract"], self.anchor)
            query = RetrievalQuery(question=question, kind="semantic", paper_ids=tuple(paper_ids),
                                   labels=("passage",), limit=12)
            plans = self.plans(query)
            plan = min((p for p in plans if p["eligible"]), key=lambda p: (p["estimated_cost_units"], p["id"]))
            result = self.execute(query, plan["id"], vector)
            rd = Reads(self.store)
            passages = []
            for evidence in result["evidence"]:
                rep = self.vectors.record(evidence["id"])
                passages.append(rd.get(rep["parent_id"])["data"])
            context = self.native.source_context.merge_passages(lexical, passages)
            return context, {"method": "exact_vector_and_lexical_source_context", "selected": plan["id"],
                "plans": plans, "work": result["work"], "vector_work": result["vector_work"],
                "source_reads": dict(rd.work), "embedding": embedding,
                "elapsed_ms": (perf_counter()-started)*1000}
        except (ValueError, RuntimeError, httpx.HTTPError) as error:
            return lexical, {"method": "lexical_source_context_fallback", "error_type": type(error).__name__,
                "elapsed_ms": (perf_counter()-started)*1000}

    def close(self):
        for name in ("native_index", "vectors", "store"):
            if hasattr(self, name):
                getattr(self, name).close()
                delattr(self, name)

    def catalog(self):
        return {
            "runtime": "grounded_relational_v2",
            "synthetic": bool(self.manifest.get("synthetic")),
            "generation_id": self.descriptor["generation_id"],
            "papers": self.papers,
            "counts": {
                "records": self.store.stats["records"],
                "vectors": len(self.vectors.ids),
                "numeric_groups": sum(g["datatype"] == "number" for g in self.native.columns.values()),
                "configuration_relations": len({g["region_id"] for g in self.native.columns.values()}),
            },
            "native_columns": len(self.native.columns),
            "native_index": self.native_index.identity,
            "native_chart_facts": sum(self.chart_fact_counts.values()),
            "examples": [{"category": c, "question": q} for c, q in (
                [("Ranking", "Which configuration has the highest success rate in fictional study 0?"),
                 ("Aggregation", "What is the mean success rate by backbone in fictional study 0?"),
                 ("Methods", "How is memory used in the fictional shopping studies?")]
                if self.manifest.get("synthetic") else EXAMPLES)],
            "cost_model": self.cost_model_info(),
            "startup": self.startup,
            "qualification": QUALIFICATION,
        }

    def source(self, record, rd, refs=()):
        region_id = record["data"].get("region_id")
        candidates = [record["id"], *record["parent_ids"], *refs]
        if region_id:
            candidates.append(region_id if region_id.startswith("region:") else "region:" + region_id)
        rid = next((i for i in candidates if i.startswith("region:")), None)
        region = record if rid == record["id"] else rd.get(rid) if rid else None
        anchors = region["anchor_ids"] if region else record["anchor_ids"]
        anchor = rd.get(anchors[0])["data"] if anchors else {}
        paper = self.papers[record["paper_id"]]
        result = {
            "synthetic": bool(record["data"].get("synthetic")),
            "paper": paper["short_name"],
            "paper_id": record["paper_id"],
            "url": paper["abstract_url"],
            "page": anchor.get("page"),
            "caption": region["data"].get("original_caption", "") if region else "",
            "region_id": rid,
            "anchor_ids": anchors,
        }
        if anchor.get("crop_path"):
            result["crop_url"] = "/api/crop?" + urlencode({"dataset": "revamp", "id": rid})
        return result

    def measurement(self, record, rd):
        d = record["data"]
        f = d["source_fact"]
        unit, status = effective_unit(f)
        rid = d["row_id"] if d["row_id"].startswith("row:") else "row:" + d["row_id"]
        return {
            "id": record["id"],
            "value": d["value"]["raw_decimal"],
            "raw_token": d["value"]["raw_token"],
            "unit": unit,
            "unit_status": status,
            "row": f["row_label"]["text"],
            "column": f["header"]["text"],
            "section": f["group"]["text"],
            "source_words": d["source"]["word_ids"],
            "source": self.source(record, rd),
            "comparison_verified": False,
            "context": f["context"],
            "uncertainty_token": d["value"].get("uncertainty_token"),
            "configuration": self.native.row_data(rid),
        }

    @staticmethod
    def _bounded(query, value):
        v = Decimal(value)
        return (
            not query.lower
            or (v >= Decimal(query.lower) if query.lower_inclusive else v > Decimal(query.lower))
        ) and (
            not query.upper
            or (v <= Decimal(query.upper) if query.upper_inclusive else v < Decimal(query.upper))
        )

    def crop(self, dataset, oid):
        if dataset != "revamp":
            raise ValueError("Only the active source generation is served")
        with self.lock:
            r = self.store.get(oid)
            if r["kind"] != "region" or not r["anchor_ids"]:
                raise ValueError("No source crop")
            a = self.store.get(r["anchor_ids"][0])["data"]
            path = (self.root / a["crop_path"]).resolve()
            if not path.is_relative_to(self.root / "data/extracted") or path.suffix != ".png":
                raise ValueError("Invalid source crop path")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != a["crop_sha256"]:
                raise ValueError("Source crop changed")
            return raw

    def embed(self, request):
        raise ValueError("Use /api/run; query vectors and execution are generation-bound")

    table_run = embed
    answer = embed
