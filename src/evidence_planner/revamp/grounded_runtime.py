"""Grounded logical programs above cost-selected physical operators."""

from collections import Counter
from time import perf_counter

import httpx

from evidence_planner.revamp import native_costs, native_ops
from evidence_planner.revamp.grounded_query import Step, compile_question
from evidence_planner.revamp.native_catalog import NativeCatalog, template_text
from evidence_planner.revamp.native_index import NativeIndex
from evidence_planner.revamp.query import Query
from evidence_planner.revamp.runtime import QUALIFICATION, PilotAPI
from evidence_planner.revamp.semantic_review import reviewed_synthesis
from evidence_planner.revamp.synthesis import render_numerical


class EvidenceAPI(PilotAPI):
    def __init__(self, root, *, compiler=compile_question, **kwargs):
        kwargs.setdefault("synthesizer", reviewed_synthesis)
        super().__init__(root, **kwargs)
        try:
            self.compiler = compiler
            self.native = NativeCatalog(self.store, self.papers)
            self.native_index = NativeIndex(self.root, self.native, self.descriptor["generation_id"])
            self.template_vectors = {r["id"] for r in self.vectors.records if template_text(r["content"])}
            self.cost_model = native_costs.load(self)
        except BaseException:
            self.close()
            raise

    def close(self):
        if hasattr(self, "native_index"):
            self.native_index.close()
            del self.native_index
        super().close()

    def catalog(self):
        out = super().catalog()
        out["native_columns"] = len(self.native.columns)
        out["native_index"] = self.native_index.identity
        out["runtime"] = "grounded_relational_v1"
        return out

    def eligible_vectors(self, q):
        return [
            oid
            for oid in super().eligible_vectors(q)
            if (q.retrieval_purpose != "explanation" or oid not in self.template_vectors)
            and (
                not q.region_ids
                or set(q.region_ids).intersection(self.vectors.record(oid).get("record_refs", []))
            )
        ]

    def plans(self, q):
        if not isinstance(q, Step):
            model, self.cost_model = self.cost_model, None
            try:
                plans = super().plans(q)
            finally:
                self.cost_model = model
        else:
            ordered = (
                all(self.native.columns[self.native.aliases[s.column]]["ordered"] for s in q.selections)
                and q.count_mode == "numeric"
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
        return super().execute(q, plan, vector)

    def interpret(self, request):
        with self.lock:
            scope, program, info = self.compiler(request["question"], self.native)
            return info | {"scope": scope.model_dump(), "program": program.model_dump() if program else None}

    def run(self, request):
        with self.lock:
            started = perf_counter()
            question = request.get("question", "").strip()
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
                q = Query(
                    question=question,
                    kind=scope.kind,
                    paper_ids=tuple(scope.paper_ids),
                    labels=tuple(scope.labels),
                    group_id=None,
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
                    group["column"] = (
                        result["measurements"][0]["column"]
                        if result["measurements"]
                        else "configuration metadata"
                    )
                    group["source"] = (
                        result["measurements"][0]["source"]
                        if result["measurements"]
                        else next((e["source"] for e in result["evidence"] if "source" in e), None)
                    )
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
        "work": dict(work),
        "vector_work": {},
        **{k: sum(r[k] for r in results) for k in ("operator_ms", "materialization_ms", "observed_ms")},
    }
