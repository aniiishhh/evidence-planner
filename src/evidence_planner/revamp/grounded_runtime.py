"""Grounded logical programs above cost-selected physical operators."""

from collections import Counter
from time import perf_counter

import httpx

from evidence_planner.revamp import native_costs, native_ops, semantic_ops
from evidence_planner.revamp.access import Reads
from evidence_planner.revamp.grounded_query import Step, compile_question
from evidence_planner.revamp.logical import RetrievalQuery, RunRequest
from evidence_planner.revamp.resources import QUALIFICATION, EvidenceResources
from evidence_planner.revamp.source_context import checked_span
from evidence_planner.revamp.synthesis import render_numerical


class EvidenceAPI(EvidenceResources):
    def __init__(self, root, *, compiler=compile_question, **kwargs):
        super().__init__(root, **kwargs)
        self.compiler = compiler
        self.cost_model = native_costs.load(self)

    def eligible_vectors(self, q):
        return [
            r["id"]
            for r in self.vectors.records
            if (not q.paper_ids or r["paper_id"] in q.paper_ids)
            and (not q.labels or r["label"] in q.labels)
            and (q.retrieval_purpose != "explanation" or r["id"] not in self.template_vectors)
            and (not q.region_ids or set(q.region_ids).intersection(r.get("record_refs", [])))
        ]

    def plans(self, q):
        if not isinstance(q, Step):
            routes = [
                ("P05", "Filter source metadata → FAISS subset"),
                ("P06", "Global FAISS → filter source metadata"),
            ]
            if q.kind == "hybrid":
                routes = [
                    (pid + "_" + join, label + " → " + joinlabel)
                    for pid, label in routes
                    for join, joinlabel in (
                        ("POST", "source posting join"),
                        ("SCAN", "measurement scan join"),
                    )
                ]
            plans = [
                {
                    "id": pid,
                    "label": label,
                    "eligible": True,
                    "reason": "Same exact eligible-vector and source-link contract",
                }
                for pid, label in routes
            ]
        else:
            ordered = (
                all(self.native.columns[self.native.aliases[s.column]]["ordered"] for s in q.selections)
                and q.count_mode == "numeric"
                and q.operation != "compare"
            )
            plans = [
                {
                    "id": pid,
                    "label": label,
                    "eligible": ok,
                    "reason": "Same grounded source selection and result contract"
                    if ok
                    else "Text/missing markers need source postings or scan",
                    "estimated_work": native_costs.work(self, q, pid),
                }
                for pid, label, ok in (
                    ("N_SCAN", "Scan source records → select", True),
                    ("N_POST", "Column postings → select", True),
                    ("N_ORDER", "Decimal covering index → source", ordered),
                )
            ]
        for plan in plans:
            plan["estimated_work"] = native_costs.work(self, q, plan["id"])
            if plan["eligible"]:
                score = native_costs.estimate(self, q, plan["id"])
                plan["estimated_cost_units"] = score
                if self.cost_model:
                    plan["estimated_ms"] = score
            else:
                plan["estimated_cost_units"] = None
        return plans

    def cost_model_info(self):
        return {
            "status": self.cost_model["status"] if self.cost_model else "uncalibrated_native_operators",
            "unit": "milliseconds" if self.cost_model else "analytical_work_units",
            "note": "Warm database/vector operator and source-materialization costs; excludes model and network latency.",
        }

    def execute(self, q, plan, vector=None):
        if isinstance(q, Step):
            return native_ops.execute(self, q, plan)
        return semantic_ops.execute(self, q, plan, vector)

    def interpret(self, request):
        with self.lock:
            scope, program, info = self.compiler(request["question"], self.native)
            return info | {"scope": scope.model_dump(), "program": program.model_dump() if program else None}

    def run(self, request):
        with self.lock:
            started = perf_counter()
            request = RunRequest.model_validate(request).model_dump()
            question = request["question"]
            if not question or len(question) > 4000:
                raise ValueError("Provide a question of 1–4000 characters")
            try:
                scope, program, info = self.compiler(question, self.native)
            except (ValueError, RuntimeError, httpx.HTTPError) as error:
                return {
                    "status": "clarification",
                    "message": "Source interpretation failed: " + str(error)[:300],
                    "options": [],
                }
            resolution_ms = (perf_counter() - started) * 1000
            if "status" in info:
                return info | {"generation_id": self.descriptor["generation_id"], "options": []}
            vector, embedding, embedding_ms = None, None, 0
            if scope.kind == "numerical":
                operations = program.steps
                query = {
                    "question": question,
                    "kind": "numerical",
                    "operation": operations[0].operation if len(operations) == 1 else "multiple",
                    "steps": program.model_dump()["steps"],
                }
            else:
                q = RetrievalQuery(
                    question=question,
                    kind=scope.kind,
                    paper_ids=tuple(scope.paper_ids),
                    labels=tuple(scope.labels),
                    operation="evidence",
                    limit=10,
                    retrieval_purpose=scope.purpose,
                    region_ids=tuple(scope.regions),
                )
                operations = [q]
                query = q.model_dump()
                start = perf_counter()
                vector, embedding = self.embedder(question, self.manifest["embedding_contract"], self.anchor)
                embedding_ms = (perf_counter() - start) * 1000
            results, traces, alternatives = [], [], []
            planning_ms = 0
            for index, operation in enumerate(operations):
                start = perf_counter()
                plans = self.plans(operation)
                selected = min(
                    (p for p in plans if p["eligible"]), key=lambda p: (p["estimated_cost_units"], p["id"])
                )
                planning_ms += (perf_counter() - start) * 1000
                try:
                    result = self.execute(operation, selected["id"], vector)
                except ValueError as error:
                    return {
                        "status": "clarification",
                        "message": str(error),
                        "query": query,
                        "options": [],
                        "resolution": info,
                    }
                if request.get("measure_alternatives", False):
                    for p in plans:
                        if p["eligible"] and p["id"] != selected["id"]:
                            other = self.execute(operation, p["id"], vector)
                            if other["signature"] != result["signature"]:
                                raise RuntimeError(
                                    "Physical alternatives disagree for the same grounded selection"
                                )
                            alternatives.append(
                                {
                                    "step": index + 1,
                                    "plan": p["id"],
                                    "observed_ms": other["observed_ms"],
                                    "work": other["work"],
                                    "vector_work": other["vector_work"],
                                }
                            )
                for group in (result.get("analytical") or {}).get("groups", []):
                    group["scope"] = getattr(operation, "label", question)
                    group["operation"] = operation.operation
                    group.setdefault("column", (
                        result["measurements"][0]["column"]
                        if result["measurements"]
                        else " / ".join(self.native.columns[self.native.aliases[s.column]]["header"] for s in operation.selections)
                        if isinstance(operation, Step)
                        else "configuration metadata"
                    ))
                    group.setdefault("source", (
                        result["measurements"][0]["source"]
                        if result["measurements"]
                        else next((e["source"] for e in result["evidence"] if "source" in e), None)
                    ))
                results.append(result)
                traces.append(
                    {
                        "step": index + 1,
                        "label": getattr(operation, "label", "Evidence retrieval"),
                        "plans": plans,
                        "selected": selected["id"],
                        "observed_ms": result["observed_ms"],
                        "work": result["work"],
                        "vector_work": result["vector_work"],
                    }
                )
            result = merge(results)
            start = perf_counter()
            context_reads = Reads(self.store)
            for span in info.get("condition_support", []):
                record = context_reads.get(span["source_id"])
                result["evidence"].append({"id": span["id"], "kind": "condition_context",
                    "text": checked_span(record, span), "source": self.source(record, context_reads),
                    "source_record_id": record["id"], "char_span": span["char_span"],
                    "qualification": "Literal context selected during interpretation; not an independently verified row-capability assertion."})
            condition_context_ms = (perf_counter() - start) * 1000
            info["condition_context_work"] = dict(context_reads.work)
            answer = None
            start = perf_counter()
            if request.get("synthesize", False):
                try:
                    answer = (
                        render_numerical(result)
                        if scope.kind == "numerical"
                        else self.synthesizer(question, result, self.descriptor["generation_id"])
                    )
                except (ValueError, RuntimeError, httpx.HTTPError) as error:
                    answer = {
                        "status": "unavailable",
                        "sentences": [],
                        "limitations": ["Answer writing unavailable; source results are retained."],
                        "error": str(error)[:200],
                        "sources": {},
                    }
            synthesis_ms = (perf_counter() - start) * 1000 if answer is not None else 0
            plans = (
                traces[0]["plans"]
                if len(traces) == 1
                else [
                    p | {"id": f"step{t['step']}:{p['id']}", "label": t["label"] + " · " + p["label"]}
                    for t in traces
                    for p in t["plans"]
                ]
            )
            return {
                "status": "ok",
                "headline": f"{len(result['measurements'])} source values · {len(traces)} operation(s)",
                "generation_id": self.descriptor["generation_id"],
                "query": query,
                "resolution": info,
                "plans": plans,
                "selected": traces[0]["selected"]
                if len(traces) == 1
                else " + ".join(t["selected"] for t in traces),
                "steps": traces,
                "result": result,
                "alternatives": alternatives,
                "embedding": embedding,
                "answer": answer,
                "timing": {
                    "resolution_ms": resolution_ms,
                    "embedding_ms": embedding_ms,
                    "planning_ms": planning_ms,
                    "condition_context_ms": condition_context_ms,
                    "operator_ms": result["operator_ms"],
                    "materialization_ms": result["materialization_ms"],
                    "synthesis_ms": synthesis_ms,
                    "total_ms": (perf_counter() - started) * 1000,
                },
                "qualification": QUALIFICATION
                + " Semantic compilation audits reduce errors; they are not an accuracy guarantee.",
                "cost_model": self.cost_model_info(),
            }


def merge(results):
    if len(results) == 1:
        return results[0]
    work = Counter()
    groups, numbers, evidence = [], {}, {}
    for r in results:
        work.update(r["work"])
        groups.extend((r.get("analytical") or {}).get("groups", []))
        numbers.update({m["id"]: m for m in r["measurements"]})
        evidence.update({e.get("id", str(e)): e for e in r["evidence"]})
    return {
        "plan": "composite",
        "measurements": list(numbers.values()),
        "evidence": list(evidence.values()),
        "analytical": {"operation": "multiple", "groups": groups} if groups else None,
        "signature": [r["signature"] for r in results],
        "attribute_coverages": [r["attribute_coverage"] for r in results if r.get("attribute_coverage")],
        "work": dict(work),
        "vector_work": {},
        **{k: sum(r[k] for r in results) for k in ("operator_ms", "materialization_ms", "observed_ms")},
    }


def serve_evidence(port, *, descriptor_path=None):
    import json
    from http.server import ThreadingHTTPServer
    from pathlib import Path

    from evidence_planner.revamp.http import make_handler

    api = EvidenceAPI(Path.cwd(), descriptor_path=descriptor_path)
    try:
        with ThreadingHTTPServer(("127.0.0.1", port), make_handler(api)) as server:
            print(
                json.dumps(
                    {
                        "url": f"http://127.0.0.1:{port}",
                        "runtime": "grounded_relational_v2",
                        "generation": api.descriptor["generation_id"],
                    }
                ),
                flush=True,
            )
            server.serve_forever()
    finally:
        api.close()
