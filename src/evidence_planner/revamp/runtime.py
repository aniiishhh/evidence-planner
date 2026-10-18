"""M7 generation-pinned dispatcher, initial work model and development API."""

import hashlib
import json
import re
import threading
from collections import Counter
from decimal import Decimal, InvalidOperation
from http.server import ThreadingHTTPServer
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode

import httpx
import numpy as np

from evidence_planner.revamp import analytical, costs
from evidence_planner.revamp.embeddings import embed_query
from evidence_planner.revamp.publication import verify_generation
from evidence_planner.revamp.query import Intent, Query, guard, translate
from evidence_planner.revamp.store import EvidenceStore
from evidence_planner.revamp.synthesis import synthesize
from evidence_planner.storage import dumps
from evidence_planner.vectors import VectorStore

EXAMPLES = [
    ("Numbers", "What is the lowest cost per trajectory reported in AutoWebWorld?"),
    ("Methods", "How does WALT discover and construct reusable tools?"),
    (
        "Linked evidence",
        "Find AutoWebWorld passages about generation costs and show the linked measurements.",
    ),
    ("Across papers", "What approaches do these papers use to verify task success?"),
    ("Figures", "Find diagrams explaining the AutoWebWorld generation pipeline."),
    ("Numbers", "What is the highest overall success rate reported in WebVoyager?"),
    ("Clarification", "What is the best score reported in WALT?"),
]
QUALIFICATION = (
    "Exactness concerns stored values/vectors. Extraction attribution is not independently verified for every cell. "
    "Source-column extrema are descriptive; experimental comparability is not established. "
    "Chart numbers remain excluded from numerical execution."
)


def size(value):
    return len(dumps(value))


class Reads:
    """Count consumed application records/bytes, not physical disk/cache I/O."""

    def __init__(self, store):
        self.store = store
        self.work = Counter()
        self.entities = {}

    def get(self, key):
        if key in self.entities:
            self.work["request_entity_cache_hits"] += 1
            return self.entities[key]
        r = self.store.get(key)
        self.entities[key] = r
        self.work["entity_fetches"] += 1
        self.work["entity_json_bytes"] += size(r)
        return r

    def posting(self, field, value):
        self.work["posting_seeks"] += 1
        ids = self.store.posting(field, value)
        self.work["posting_entries"] += len(ids)
        self.work["posting_value_bytes"] += sum(len(i.encode()) for i in ids)
        return ids

    def links(self, key):
        self.work["relation_seeks"] += 1
        links = self.store.links(key)
        self.work["relation_entries"] += len(links)
        self.work["relation_json_bytes"] += sum(map(size, links))
        return links

    def ordered(self, group, direction, limit):
        self.work["ordered_seeks"] += 1
        rows = self.store.ordered(group, direction=direction, limit=limit)
        self.work["ordered_entries"] += len(rows)
        self.work["cover_json_bytes"] += sum(map(size, rows))
        return rows


class PilotAPI:
    asset_directory = Path(__file__).parent / "web"

    def __init__(
        self, root, *, translator=translate, embedder=embed_query, synthesizer=synthesize, verify=True
    ):
        self.root = Path(root).resolve()
        active = json.loads((self.root / "artifacts/revamp/active.json").read_text())
        if active["runtime"] != "revamp_M7":
            raise ValueError("Unsupported active pilot runtime")
        self.descriptor = json.loads((self.root / active["descriptor"]).read_text())
        if any(self.descriptor[k] != active[k] for k in ("generation_id", "manifest_sha256")):
            raise ValueError("Active pilot descriptor changed; explicitly activate the new generation")
        # Verification uses the publication's bound relative paths; serve from the repository root.
        if verify:
            verify_generation(self.descriptor)
        self.path = self.root / self.descriptor["path"]
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.store = EvidenceStore(self.path / "rocksdb", generation_id=self.descriptor["generation_id"])
        try:
            self.vectors = VectorStore(self.path / "faiss")
            if self.vectors.manifest["source_generation"] != self.descriptor["generation_id"]:
                raise ValueError("Vector/evidence generations differ")
            self.anchor = np.load(self.path / "compatibility-anchor.npy", allow_pickle=False)
            self.translator, self.embedder = translator, embedder
            self.synthesizer = synthesizer
            self.lock = threading.Lock()
            start = perf_counter()
            rd = Reads(self.store)
            self.papers = {}
            for oid in rd.posting("kind", "paper"):
                p = rd.get(oid)
                self.papers[p["paper_id"]] = {
                    k: p["data"][k] for k in ("short_name", "title", "abstract_url")
                }
            self.groups = {}
            for gid, stats in self.store.stats["numeric_groups"].items():
                witness = rd.get(rd.ordered(gid, "lower", 1)[0]["id"])
                f = witness["data"]["source_fact"]
                region = rd.get(stats["region_id"])
                self.groups[gid] = {
                    "id": gid,
                    "paper_id": witness["paper_id"],
                    "region_id": stats["region_id"],
                    "header": f["header"]["text"],
                    "metric": f["metric"],
                    "section": f["group"]["text"],
                    "unit": stats["unit"],
                    "count": stats["count"],
                    "caption": region["data"]["original_caption"],
                    "row_labels": [],
                }
            # Row labels aid intent resolution, never source answers or physical selection.
            for oid in rd.posting("kind", "row"):
                row = rd.get(oid)
                for g in self.groups.values():
                    if g["region_id"] in row["parent_ids"]:
                        g["row_labels"].append(row["data"]["label"])
            self.region_sizes = {}
            for g in self.groups.values():
                rid = g["region_id"]
                if rid not in self.region_sizes:
                    self.region_sizes[rid] = len(rd.posting("region_id", rid))
            configs = {}
            for oid in rd.posting("kind", "configuration"):
                config = rd.get(oid)
                region_id = next(p for p in config["parent_ids"] if p.startswith("region:"))
                configs.setdefault(region_id, []).append(config)
            for region_id, members in configs.items():
                region = rd.get(region_id)
                gid = "rows:" + region_id
                self.groups[gid] = {
                    "id": gid,
                    "paper_id": members[0]["paper_id"],
                    "region_id": region_id,
                    "header": "Configuration rows",
                    "metric": "configuration metadata",
                    "section": "",
                    "unit": "row",
                    "count": len(members),
                    "caption": region["data"].get("original_caption", ""),
                    "row_labels": [r["data"]["label"] for r in members],
                    "relation": "configuration",
                    "field_headers": sorted({v["header"] for r in members for v in r["data"]["fields"]}),
                    "parent_count": len(rd.posting("parent", region_id)),
                }
                self.region_sizes.setdefault(region_id, len(rd.posting("region_id", region_id)))
            for g in self.groups.values():
                g["excluded_counts"] = {"missing": 0, "ineligible": 0}
            for oid in rd.posting("kind", "measurement"):
                r = rd.get(oid)
                d = r["data"]
                if d.get("group_id") in self.groups and not d["source_numeric_eligible"]:
                    key = "missing" if d["value"]["kind"] == "missing" else "ineligible"
                    self.groups[d["group_id"]]["excluded_counts"][key] += 1
            self.vector_counts = Counter(r["paper_id"] for r in self.vectors.records)
            self.vector_label_counts = Counter((r["paper_id"], r["label"]) for r in self.vectors.records)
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
                "catalog_ms": (perf_counter() - start) * 1000,
                "catalog_work": dict(rd.work),
                "note": "Catalog/statistics are loaded once at startup; excluded from query counters. Publication verification is also startup work.",
            }
            self.cost_model = costs.load(self)
        except BaseException:
            self.close()
            raise

    def close(self):
        if hasattr(self, "vectors"):
            self.vectors.close()
        self.store.close()

    def catalog(self):
        return {
            "runtime": "revamp_M7",
            "generation_id": self.descriptor["generation_id"],
            "papers": self.papers,
            "counts": {
                "records": self.store.stats["records"],
                "vectors": len(self.vectors.ids),
                "numeric_groups": sum(not g.get("relation") for g in self.groups.values()),
                "configuration_relations": sum(bool(g.get("relation")) for g in self.groups.values()),
            },
            "examples": [{"category": c, "question": q} for c, q in EXAMPLES],
            "cost_model": self.cost_model_info(),
            "startup": self.startup,
            "qualification": QUALIFICATION,
        }

    def resolve(self, request):
        if not isinstance(request, dict) or set(request) - {
            "question",
            "choice",
            "measure_alternatives",
            "synthesize",
        }:
            raise ValueError("Expected question, optional clarification choice and measure_alternatives")
        question = request.get("question")
        if not isinstance(question, str) or not 3 <= len(question.strip()) <= 3000:
            raise ValueError("Enter a question of 3–3000 characters")
        if "measure_alternatives" in request and type(request["measure_alternatives"]) is not bool:
            raise ValueError("measure_alternatives must be boolean")
        if "synthesize" in request and type(request["synthesize"]) is not bool:
            raise ValueError("synthesize must be boolean")
        blocked = guard(question)
        if blocked:
            return None, {"status": "unsupported", "message": blocked, "options": []}
        intent, provenance = self.translator(question, self.papers, list(self.groups.values()))
        intent = Intent.model_validate(intent)
        if set(intent.paper_ids) - self.papers.keys() or set(intent.group_ids) - self.groups.keys():
            raise ValueError("Language resolver returned an unknown source")
        if intent.unresolved or intent.kind == "unsupported":
            return None, {
                "status": "clarification",
                "message": "; ".join(intent.unresolved)
                or "This request needs an operation not supported in this milestone.",
                "options": [],
                "translation": provenance,
            }
        # An inferred reporting paper must be explicitly present. Do not add a corpus filter by association.
        for pid in intent.paper_ids:
            if self.papers[pid]["short_name"].lower() not in question.lower() and pid not in question:
                return None, {
                    "status": "clarification",
                    "message": "Please name the reporting paper or search across all three papers.",
                    "options": [],
                }
        groups = [self.groups[g] for g in intent.group_ids]
        paired_columns = False
        if intent.kind == "numerical":
            if intent.labels:
                return None, {
                    "status": "clarification",
                    "message": "Numerical operators currently use table source columns, not a semantic evidence-type filter.",
                    "options": [],
                }
            # Generic score rankings cannot inherit a model's unrequested single-column choice.
            if re.search(r"\b(best|highest|lowest|maximum|minimum)\b.*\bscores?\b", question, re.I):
                scoped = [
                    g
                    for g in self.groups.values()
                    if g["unit"] == "percent" and (not intent.paper_ids or g["paper_id"] in intent.paper_ids)
                ]
                literal = [
                    g
                    for g in scoped
                    if len(g["header"].strip()) >= 3 and g["header"].strip().casefold() in question.casefold()
                ]
                groups = literal or scoped
            if re.search(r"\b(charts?|graphs?|figures?|curves?)\b", question, re.I):
                return None, {
                    "status": "clarification",
                    "message": "Chart and curve numbers are not eligible for numerical execution yet. I can retrieve their original evidence instead.",
                    "options": [],
                }
            if (
                re.search(r"\b(using|that use|trained|fine.tuned)\b", question, re.I)
                and not intent.row_filters
                and not intent.row_contains
            ):
                return None, {
                    "status": "clarification",
                    "message": "Those configuration or evaluation conditions are not verified for numerical filtering yet. Please ask for a reported source column without that condition.",
                    "options": [],
                }
            groups = [g for g in groups if not intent.paper_ids or g["paper_id"] in intent.paper_ids]
            choice = request.get("choice")
            if choice is not None:
                if not isinstance(choice, str) or choice not in {g["id"] for g in groups}:
                    raise ValueError("Clarification choice does not belong to this question")
                groups = [self.groups[choice]]
            paired_columns = (
                intent.operation in analytical.PAIRED and len(groups) == 2 and not request.get("choice")
            )
            if len(groups) != 1 and not paired_columns:
                return None, {
                    "status": "clarification",
                    "message": "Which reported column should I use?"
                    if groups
                    else "I could not identify an eligible table column. Please specify the metric and reporting paper.",
                    "options": [{"id": g["id"], "label": self.group_label(g)} for g in groups],
                    "translation": provenance,
                }
            if intent.operation == "evidence":
                raise ValueError("Numerical intent must specify a numerical operation")
            if groups[0].get("relation") == "configuration" and (
                intent.operation not in {"count", "distinct", "count_distinct"}
                or intent.distinct_field == "value"
                and intent.operation != "count"
            ):
                return None, {
                    "status": "clarification",
                    "message": "Configuration rows support counts and distinct metadata fields; choose a numerical source column for arithmetic.",
                    "options": [],
                }
            allowed_fields = {"value", "row", "row_group", "configuration", "backbone", "model_size"}
            fields = [*intent.group_by]
            if intent.operation in {"distinct", "count_distinct"}:
                fields.append(intent.distinct_field)
            else:
                intent = intent.model_copy(update={"distinct_field": "value"})
            for name in fields:
                if name not in allowed_fields and not name.startswith("field:"):
                    raise ValueError("Unsupported grouping or distinct field")
            for selector in [*intent.row_filters, *intent.exclude_rows, *intent.operand_rows]:
                if not selector or selector.casefold() not in question.casefold():
                    raise ValueError(
                        "Row conditions and operands must use literal selectors from the question"
                    )
            if intent.operation in analytical.PAIRED and len(intent.operand_rows) != 2:
                return None, {
                    "status": "clarification",
                    "message": "Please name exactly two rows, identifying the target and baseline for the comparison.",
                    "options": [],
                }
            if intent.count_mode != "numeric" and intent.operation != "count":
                raise ValueError("Missing/all population modes apply to counts only")
            if intent.row_contains and intent.row_contains.casefold() not in question.casefold():
                raise ValueError("Row filter must be literal text from the question")
            if intent.row_contains and re.search(
                r"(?:reported|listed|shown)\s+(?:in|by)\s+" + re.escape(intent.row_contains) + r"\b",
                question,
                re.I,
            ):
                return None, {
                    "status": "clarification",
                    "message": "The reporting paper and result row were ambiguous. Please rephrase with the metric and reporting paper.",
                    "options": [],
                }
            for bound in (intent.lower, intent.upper):
                if bound:
                    try:
                        value = Decimal(bound)
                    except InvalidOperation:
                        raise ValueError("Invalid numeric bound") from None
                    if not value.is_finite() or bound not in question:
                        raise ValueError("Numeric bounds must be finite literal values from the question")
            if intent.lower and intent.upper and Decimal(intent.lower) > Decimal(intent.upper):
                raise ValueError("Lower bound exceeds upper bound")
        elif (
            intent.group_ids
            or intent.operation != "evidence"
            or intent.row_contains
            or intent.lower
            or intent.upper
            or intent.group_by
            or intent.row_filters
            or intent.exclude_rows
            or intent.operand_rows
        ):
            raise ValueError("Semantic evidence cannot silently apply numerical restrictions")
        q = Query(
            question=question,
            kind=intent.kind,
            paper_ids=tuple(intent.paper_ids),
            labels=tuple(intent.labels),
            group_id=groups[0]["id"] if intent.kind == "numerical" else None,
            relation_kind="configuration"
            if intent.kind == "numerical" and groups[0].get("relation") == "configuration"
            else "measurement",
            operation=intent.operation,
            direction="lower"
            if intent.operation == "min"
            else "higher"
            if intent.operation == "max"
            else intent.direction,
            row_contains=intent.row_contains,
            lower=intent.lower,
            upper=intent.upper,
            lower_inclusive=intent.lower_inclusive,
            upper_inclusive=intent.upper_inclusive,
            limit=1 if intent.operation in ("min", "max") else intent.limit,
            requirements=tuple(intent.requirements),
            group_by=tuple(intent.group_by),
            distinct_field=intent.distinct_field,
            count_mode=intent.count_mode,
            row_filters=tuple(intent.row_filters),
            exclude_rows=tuple(intent.exclude_rows),
            operand_rows=tuple(intent.operand_rows),
            operand_groups=tuple(g["id"] for g in groups) if paired_columns else (),
            projection=("value", "unit", "row", "column", "source")
            if intent.kind == "numerical"
            else ("source_text", "source", "linked_measurements")
            if intent.kind == "hybrid"
            else ("source_text", "source"),
            unit=groups[0]["unit"] if intent.kind == "numerical" else None,
            semantic_predicate=question if intent.kind != "numerical" else None,
            completeness=(
                "complete_eligible_source_column"
                if intent.operation in analytical.OPS or intent.group_by
                else "top_k_of_one_indexed_source_column"
            )
            if intent.kind == "numerical"
            else "measurements_source_linked_to_retrieved_evidence"
            if intent.kind == "hybrid"
            else "exact_vector_top_k",
        )
        return q, {"translation": provenance}

    def group_label(self, g):
        return " · ".join(
            str(x)
            for x in [
                self.papers[g["paper_id"]]["short_name"],
                g["header"],
                g["section"],
                g["unit"],
                g["region_id"].split("-table-")[-1] + " (source table index)",
            ]
            if x
        )

    def cost_model_info(self):
        return {
            "status": self.cost_model["status"] if self.cost_model else "initial_uncalibrated",
            "unit": "milliseconds" if self.cost_model else "analytical_work_units",
            "note": "Measured operator/source costs for this generation; broader scale validation remains M11."
            if self.cost_model
            else "No compatible measured model; initial analytical work units are exposed explicitly.",
        }

    def plans(self, q):
        """Positive work-based estimates. No route quotas or legacy timings."""
        plans = []

        def add(pid, label, score, work, eligible=True, reason="Same requested result contract"):
            plans.append(
                {
                    "id": pid,
                    "label": label,
                    "eligible": eligible,
                    "reason": reason,
                    "estimated_cost_units": round(score, 3) if eligible else None,
                    "estimated_work": work,
                }
            )

        m = self.store.stats["kinds"]["measurement"]
        n = len(self.vectors.ids)
        subset = sum(
            count
            for (pid, label), count in self.vector_label_counts.items()
            if (not q.paper_ids or pid in q.paper_ids) and (not q.labels or label in q.labels)
        )
        if q.kind == "numerical":
            g = self.groups[q.group_id]
            region_n, group_n = g.get("parent_count", self.region_sizes[g["region_id"]]), g["count"]
            if q.relation_kind == "configuration":
                m = self.store.stats["kinds"]["configuration"]
            constrained = bool(q.row_contains or q.row_filters or q.exclude_rows or q.lower or q.upper)
            entries = (
                group_n
                if constrained or q.operation in analytical.OPS or q.group_by or q.operation == "lookup"
                else min(group_n, q.limit)
            )
            record_kb = (
                self.store.stats["numeric_groups"].get(q.group_id, {}).get("average_record_bytes", 1024)
                / 1024
            )
            add("N_SCAN", "Scan measurements", 1 + m * (1 + 0.1 * record_kb), {"entity_fetches": m})
            add(
                "N_POST",
                "Region posting → filter → rank",
                2 + region_n * (1 + 0.1 * record_kb),
                {"posting_entries": region_n, "entity_fetches": region_n},
            )
            add(
                "N_ORDER",
                "Ordered covering index → source",
                4 + entries * 0.65 + q.limit,
                {"ordered_entries": entries, "measurement_fetches_upper_bound": q.limit},
                not bool(q.row_contains) and q.count_mode == "numeric" and q.relation_kind == "measurement",
                "Literal row predicate or explicit missing-value count needs posting/scan access"
                if q.row_contains or q.count_mode != "numeric" or q.relation_kind == "configuration"
                else "Exact source-column index; bounds checked before source fetch",
            )
        else:
            for pid, label, cost in [
                ("P05", "Filter metadata → build subset → FAISS", 3 + subset * 0.07 + subset * 0.12),
                (
                    "P06",
                    "Global FAISS → filter candidates",
                    2 + n * 0.12 + min(n, q.limit * n / max(1, subset)) * 0.25,
                ),
            ]:
                add(
                    pid,
                    label,
                    cost,
                    {
                        "vector_comparisons_lower_bound": subset if pid == "P05" else n,
                        "eligible_vectors": subset,
                        "subset_build_rows": subset if pid == "P05" else 0,
                    },
                )
            if q.kind == "hybrid":
                base = plans
                plans = []
                # Fanout is deliberately a coarse prior. Observed fanout is reported, calibration comes in M11.
                expected = min(m, q.limit * 24)
                for vector in base:
                    for join, cost in (("POST", 2 + expected * 1.4), ("SCAN", 1 + m * 1.4)):
                        add(
                            vector["id"] + "_" + join,
                            vector["label"]
                            + " → "
                            + ("source-region posting join" if join == "POST" else "measurement scan join"),
                            vector["estimated_cost_units"] + cost,
                            vector["estimated_work"]
                            | {"join_candidate_records_prior": expected if join == "POST" else m},
                            reason="Linked evidence only; no global optimum or configuration-property claim",
                        )
        if self.cost_model:
            for plan in plans:
                if plan["eligible"]:
                    plan["initial_work_units"] = plan["estimated_cost_units"]
                    plan["estimated_cost_units"] = costs.estimate(self, q, plan["id"])
                    plan["estimated_ms"] = plan["estimated_cost_units"]
                    plan["cost_model"] = self.cost_model["status"]
        return plans

    def _numeric(self, q, plan, rd):
        g = self.groups[q.group_id]
        direction = q.direction
        if q.row_filters or q.exclude_rows:
            rows, _ = analytical.candidates(q, plan, rd, g, self._bounded)
            rows.sort(
                key=lambda r: (
                    Decimal(r["data"]["value"]["raw_decimal"]).copy_negate()
                    if direction == "higher"
                    else Decimal(r["data"]["value"]["raw_decimal"]),
                    r["id"],
                )
            )
            return rows[: q.limit]
        if plan == "N_ORDER":
            all_entries = bool(q.lower or q.upper or q.operation == "lookup")
            covers = rd.ordered(q.group_id, direction, None if all_entries else q.limit)
            ids = [c["id"] for c in covers if self._bounded(q, c["value"])][: q.limit]
            return [rd.get(i) for i in ids]
        ids = (
            rd.posting("kind", "measurement") if plan == "N_SCAN" else rd.posting("region_id", g["region_id"])
        )
        rows = []
        for oid in ids:
            r = rd.get(oid)
            d = r["data"]
            if (
                r["kind"] != "measurement"
                or not d.get("source_numeric_eligible")
                or d.get("group_id") != q.group_id
            ):
                continue
            if (
                q.row_contains
                and q.row_contains.casefold() not in d["source_fact"]["row_label"]["text"].casefold()
            ):
                continue
            if self._bounded(q, d["value"]["raw_decimal"]):
                rows.append(r)
        rows.sort(
            key=lambda r: (
                Decimal(r["data"]["value"]["raw_decimal"]).copy_negate()
                if direction == "higher"
                else Decimal(r["data"]["value"]["raw_decimal"]),
                r["id"],
            )
        )
        return rows[: q.limit]

    @staticmethod
    def _bounded(q, value):
        v = Decimal(value)
        return (not q.lower or (v >= Decimal(q.lower) if q.lower_inclusive else v > Decimal(q.lower))) and (
            not q.upper or (v <= Decimal(q.upper) if q.upper_inclusive else v < Decimal(q.upper))
        )

    def eligible_vectors(self, q):
        return [
            r["id"]
            for r in self.vectors.records
            if (not q.paper_ids or r["paper_id"] in q.paper_ids) and (not q.labels or r["label"] in q.labels)
        ]

    def execute(self, q, plan, vector=None):
        rd = Reads(self.store)
        started = perf_counter()
        evidence, measurements, vector_work, analysis = [], [], {}, None
        if q.kind == "numerical":
            if q.relation_kind == "configuration":
                analysis, configs = analytical.configurations(q, plan, rd, self.groups[q.group_id])
                for config in configs:
                    evidence.append(
                        {
                            "id": config["id"],
                            "kind": "configuration",
                            "text": json.dumps(config["data"]),
                            "score": None,
                            "source": self.source(config, rd),
                        }
                    )
            elif q.operation in analytical.OPS or q.group_by:
                analysis, measurements = analytical.execute(
                    q, plan, rd, self.groups[q.group_id], self._bounded
                )
            else:
                measurements = self._numeric(q, plan, rd)
        else:
            eligible = None
            filters = {}
            if len(q.paper_ids) == 1:
                filters["paper_id"] = q.paper_ids[0]
            if len(q.labels) == 1:
                filters["label"] = q.labels[0]
            if len(q.paper_ids) > 1 or len(q.labels) > 1 or q.retrieval_purpose != "all" or q.region_ids:
                # Multiple reporting-paper filters are an explicit union, not silent filter dropping.
                eligible = self.eligible_vectors(q)
                filters = None
                rd.work["resident_vector_metadata_rows_examined"] += len(self.vectors.records)
            found = self.vectors.search(
                vector, eligible=eligible, filters=filters, k=q.limit, plan=plan.split("_")[0], mode="exact"
            )
            vector_work = found["work"]
            regions, join_links = set(), []
            for hit in found["hits"]:
                r = self.vectors.record(hit["id"])
                rd.work["vector_result_metadata_fetches"] += 1
                parent = rd.get(r["parent_id"])
                source = self.source(parent, rd, r.get("record_refs", []))
                evidence.append(
                    {
                        "id": r["id"],
                        "kind": r["label"],
                        "text": r["content"],
                        "score": hit["score"],
                        "source": source,
                    }
                )
                if q.kind == "hybrid":
                    regions.update(i for i in r.get("record_refs", []) if i.startswith("region:"))
                    for link in rd.links(parent["id"]):
                        if link["support_status"] == "document_source_link" and link["other_id"].startswith(
                            "region:"
                        ):
                            regions.add(link["other_id"])
                            join_links.append(link)
            if q.kind == "hybrid":
                if plan.endswith("_POST"):
                    ids = sorted(
                        {oid for region in sorted(regions) for oid in rd.posting("region_id", region)}
                    )
                else:
                    ids = rd.posting("kind", "measurement")
                for oid in ids:
                    r = rd.get(oid)
                    if (
                        r["kind"] == "measurement"
                        and r["data"].get("source_numeric_eligible")
                        and r["data"].get("region_id") in regions
                    ):
                        measurements.append(r)
                measurements.sort(key=lambda r: r["id"])
                rd.work["joined_regions"] = len(regions)
                rd.work["joined_measurements"] = len(measurements)
                evidence.append(
                    {"kind": "join_provenance", "links": join_links, "region_ids": sorted(regions)}
                )
        operator_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        numbers = [self.measurement(r, rd) for r in measurements]
        materialization_ms = (perf_counter() - started) * 1000
        signature = {
            "evidence": [r["id"] for r in evidence if "id" in r],
            "measurements": [r["id"] for r in measurements],
        }
        if analysis is not None:
            signature["analytical"] = analysis
        return {
            "plan": plan,
            "evidence": evidence,
            "measurements": numbers,
            "analytical": analysis,
            "signature": signature,
            "work": dict(rd.work),
            "vector_work": vector_work,
            "operator_ms": operator_ms,
            "materialization_ms": materialization_ms,
            "observed_ms": operator_ms + materialization_ms,
        }

    def source(self, record, rd, refs=()):
        region_id = record["data"].get("region_id")
        candidates = [record["id"], *record["parent_ids"], *refs]
        if region_id and region_id.startswith("region:"):
            candidates.append(region_id)
        region_id = next((i for i in candidates if i.startswith("region:")), None)
        region = record if region_id == record["id"] else rd.get(region_id) if region_id else None
        anchors = region["anchor_ids"] if region else record["anchor_ids"]
        anchor = rd.get(anchors[0])["data"] if anchors else {}
        p = self.papers[record["paper_id"]]
        source = {
            "paper": p["short_name"],
            "paper_id": record["paper_id"],
            "url": p["abstract_url"],
            "page": anchor.get("page"),
            "caption": region["data"].get("original_caption", "") if region else "",
            "region_id": region_id,
            "anchor_ids": anchors,
        }
        if anchor.get("crop_path"):
            source["crop_url"] = "/api/crop?" + urlencode({"dataset": "revamp", "id": region_id})
        return source

    def measurement(self, r, rd):
        d = r["data"]
        f = d["source_fact"]
        return {
            "id": r["id"],
            "value": d["value"]["raw_decimal"],
            "raw_token": d["value"]["raw_token"],
            "unit": d["value"]["unit"],
            "row": f["row_label"]["text"],
            "column": f["header"]["text"],
            "section": f["group"]["text"],
            "source_words": d["source"]["word_ids"],
            "source": self.source(r, rd),
            "comparison_verified": False,
            "context": f["context"],
            "uncertainty_token": d["value"].get("uncertainty_token"),
        }

    def run(self, request):
        # Native store/index handles are shared by HTTP threads; keep each trace atomic.
        with self.lock:
            start = perf_counter()
            q, resolution = self.resolve(request)
            resolution_ms = (perf_counter() - start) * 1000
            if q is None:
                return resolution | {
                    "generation_id": self.descriptor["generation_id"],
                    "resolution_ms": resolution_ms,
                }
            planning_start = perf_counter()
            plans = self.plans(q)
            selected = min(
                (p for p in plans if p["eligible"]), key=lambda p: (p["estimated_cost_units"], p["id"])
            )
            planning_ms = (perf_counter() - planning_start) * 1000
            embedding_start = perf_counter()
            vector, embedding = (
                (None, None)
                if q.kind == "numerical"
                else self.embedder(q.question, self.manifest["embedding_contract"], self.anchor)
            )
            embedding_ms = (perf_counter() - embedding_start) * 1000 if vector is not None else 0
            try:
                result = self.execute(q, selected["id"], vector)
            except ValueError as error:
                return {
                    "status": "clarification",
                    "message": str(error),
                    "options": [],
                    "generation_id": self.descriptor["generation_id"],
                    "query": q.model_dump(),
                }
            alternatives = []
            if request.get("measure_alternatives", False):
                for p in plans:
                    if p["eligible"] and p["id"] != selected["id"]:
                        other = self.execute(q, p["id"], vector)
                        if result["signature"] != other["signature"]:
                            raise RuntimeError("Eligible physical plans disagreed")
                        alternatives.append(
                            {k: other[k] for k in ("plan", "work", "vector_work", "observed_ms")}
                        )
            numbers = result["measurements"]
            if q.kind == "numerical":
                analysis = result.get("analytical")
                headline = (
                    f"{numbers[0]['value']} {numbers[0]['unit']} · {numbers[0]['row']}"
                    if numbers
                    else "No stored values match the requested conditions."
                )
                if analysis:
                    rows = analysis["groups"]
                    headline = (
                        f"{q.operation}: {rows[0].get('value')} {rows[0]['unit']}"
                        if len(rows) == 1
                        else f"{len(rows)} groups · {q.operation}"
                    )
            else:
                headline = f"{sum('id' in e for e in result['evidence'])} source excerpts"
                if q.kind == "hybrid":
                    headline += f" · {len(numbers)} linked measurements"
            synthesis_start = perf_counter()
            answer = None
            if request.get("synthesize", False):
                try:
                    answer = self.synthesizer(q.question, result, self.descriptor["generation_id"])
                except (RuntimeError, ValueError, httpx.HTTPError):
                    answer = {
                        "status": "unavailable",
                        "sentences": [],
                        "limitations": ["Answer writing is unavailable; original evidence is shown."],
                        "sources": {},
                    }
            synthesis_ms = (perf_counter() - synthesis_start) * 1000 if answer is not None else 0
            return {
                "status": "ok",
                "headline": headline,
                "generation_id": self.descriptor["generation_id"],
                "query": q.model_dump(),
                "resolution": resolution,
                "plans": plans,
                "selected": selected["id"],
                "result": result,
                "alternatives": alternatives,
                "embedding": embedding,
                "answer": answer,
                "timing": {
                    "resolution_ms": resolution_ms,
                    "embedding_ms": embedding_ms,
                    "planning_ms": planning_ms,
                    "operator_ms": result["operator_ms"],
                    "materialization_ms": result["materialization_ms"],
                    "synthesis_ms": synthesis_ms,
                    "total_ms": (perf_counter() - start) * 1000,
                },
                "qualification": QUALIFICATION,
                "cost_model": self.cost_model_info(),
            }

    def interpret(self, request):
        with self.lock:
            q, info = self.resolve(request)
            return info | ({"status": "resolved", "query": q.model_dump()} if q else {})

    def embed(self, request):
        raise ValueError("Use /api/run; query embeddings are generation-bound inside the dispatcher")

    table_run = embed
    answer = embed

    def crop(self, dataset, oid):
        if dataset != "revamp":
            raise ValueError("This runtime serves only the active revamp generation")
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


def serve_pilot(port):
    from evidence_planner.revamp.grounded_runtime import EvidenceAPI
    from evidence_planner.server import make_handler

    api = EvidenceAPI(Path.cwd())
    try:
        with ThreadingHTTPServer(("127.0.0.1", port), make_handler(api)) as server:
            print(
                json.dumps(
                    {
                        "url": f"http://127.0.0.1:{port}",
                        "runtime": "grounded_relational_v1",
                        "generation": api.descriptor["generation_id"],
                    }
                ),
                flush=True,
            )
            server.serve_forever()
    finally:
        api.close()
