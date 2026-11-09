"""Grounded logical programs above cost-selected physical operators."""

from collections import Counter
from time import perf_counter

import httpx

from evidence_planner.revamp import native_costs, native_ops, semantic_ops
from evidence_planner.revamp.access import Reads
from evidence_planner.revamp.grounded_query import Step, compile_question
from evidence_planner.revamp.logical import RetrievalQuery, RunRequest
from evidence_planner.revamp.resources import QUALIFICATION, EvidenceResources
from evidence_planner.revamp.retrieval_stages import explanation_stages, stage_label
from evidence_planner.revamp.source_context import checked_span
from evidence_planner.revamp.synthesis import render_numerical


def select_primary_plan(plans):
    """Reference scans are diagnostics, not normal production candidates."""
    from evidence_planner.revamp.presentation import REFERENCE_ROUTES

    primary = [p for p in plans if p['eligible'] and p['id'] not in REFERENCE_ROUTES
               and p.get('role') != 'reference' and p.get('estimated_cost_units') is not None]
    if not primary:
        raise ValueError('No eligible primary route can execute this operation')
    return min(primary, key=lambda p: (p['estimated_cost_units'], p['id']))


class EvidenceAPI(EvidenceResources):
    def __init__(self, root, *, compiler=compile_question, chart_reader=None, chart_synthesizer=None, **kwargs):
        from evidence_planner.revamp.chart_answering import read_chart_context, synthesize_chart_answer

        super().__init__(root, **kwargs)
        self.compiler = compiler
        self.chart_reader = chart_reader or read_chart_context
        self.chart_synthesizer = chart_synthesizer or synthesize_chart_answer
        self.cost_model = native_costs.load(self)
        self._last_operator_finished = perf_counter()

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
                }
                for pid, label, ok in (
                    ("N_SCAN", "Scan source records → select", True),
                    ("N_POST", "Column postings → select", True),
                    ("N_ORDER", "Decimal covering index → source", ordered),
                )
            ]
        profile = None
        if not isinstance(q, Step):
            from evidence_planner.revamp.cost_features import retrieval_profile

            profile = retrieval_profile(self, q, self.eligible_vectors(q))
        state = native_costs.runtime_state(self)
        for plan in plans:
            from evidence_planner.revamp.presentation import REFERENCE_ROUTES

            plan['role'] = 'reference' if plan['id'] in REFERENCE_ROUTES else 'primary'
            plan["estimated_work"] = native_costs.work(self, q, plan["id"], profile=profile)
            plan["estimated_work"].update(state)
            plan["estimated_work"]["op_hybrid"] = float(not isinstance(q, Step) and q.kind == 'hybrid')
            calibrated_routes = self.cost_model.get('calibrated_routes') if self.cost_model else None
            if plan["eligible"] and calibrated_routes is not None and plan['id'] not in calibrated_routes:
                # A diagnostic route can still be executed, but coefficients
                # never fitted for it are not a measured millisecond forecast.
                plan['estimated_cost_units'] = None
                plan['estimate_status'] = 'not_calibrated_for_this_route'
            elif plan["eligible"]:
                score = native_costs.estimate(self, q, plan["id"], features=plan["estimated_work"])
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
            "model_family": self.cost_model.get("model_family", "nonnegative_linear") if self.cost_model else None,
            "note": "Local operator, source materialization and result assembly, conditioned on recent activity; excludes planning, model/network latency and response serialization.",
        }

    def execute(self, q, plan, vector=None):
        started = perf_counter()
        if isinstance(q, Step):
            result = native_ops.execute(self, q, plan)
        else:
            result = semantic_ops.execute(self, q, plan, vector)
        result["core_observed_ms"] = result["observed_ms"]
        finished = perf_counter()
        result["observed_ms"] = (finished - started) * 1000
        if self is not None:
            self._last_operator_finished = finished
        result["result_overhead_ms"] = max(0, result["observed_ms"] - result["core_observed_ms"])
        return result

    def interpret(self, request):
        with self.lock:
            scope, program, info = self.compiler(request["question"], self.native)
            return info | {"scope": scope.model_dump(), "program": program.model_dump() if program else None}

    def run(self, request):
        with self.lock:
            return self._run(request)

    def _run(self, request, *, allow_multi=True, paper_bound=None, operation_budget=6, source_request=None):
        """Internal dispatch while the public entry point owns the request lock."""
        started = perf_counter()
        request = RunRequest.model_validate(request).model_dump()
        question = request["question"]
        if not question or len(question) > 4000:
            raise ValueError("Provide a question of 1–4000 characters")
        try:
            compiler_options = {"source_request": source_request} if source_request and self.compiler is compile_question else {}
            scope, program, info = self.compiler(question, self.native, **compiler_options)
        except (ValueError, RuntimeError, httpx.HTTPError) as error:
            return {
                "status": "clarification",
                "message": "Source interpretation failed: " + str(error)[:300],
                "options": [],
            }
        resolution_ms = (perf_counter() - started) * 1000
        if "status" in info:
            return info | {"generation_id": self.descriptor["generation_id"], "options": []}
        if getattr(scope, 'discovery_scope', 'selected_sources') == 'corpus':
            if scope.kind == 'numerical' or paper_bound or source_request or scope.multi_requests:
                return {'status': 'clarification', 'message': 'Corpus discovery cannot escape a numerical or per-paper contract.', 'options': []}
            # The metadata shortlist nominates sources; it is not an executable
            # restriction on a genuinely corpus-wide evidence search.
            scope.paper_ids, scope.regions = [], []
        info['compiled_scope'] = scope.model_dump()
        info.setdefault('scope', scope.model_dump())
        if scope.multi_requests:
            if not allow_multi:
                return {"status": "clarification", "message": "Nested multi-source plans are not allowed.", "options": []}
            from evidence_planner.revamp.multi_source import run_multi

            return run_multi(self, request, scope, info, started, resolution_ms)
        if paper_bound:
            selected_papers = set(scope.paper_ids) | {self.native.regions[r]["paper_id"] for r in scope.regions}
            if selected_papers - {paper_bound}:
                return {"status": "clarification", "message": "Subquery escaped its reporting-paper scope.", "options": []}
            scope.paper_ids = [paper_bound]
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
            operations = explanation_stages(
                q, {rid: region["paper_id"] for rid, region in self.native.regions.items()}
            )
            query = q.model_dump()
            if operations != [q]:
                query["retrieval_steps"] = [operation.model_dump() for operation in operations]
            start = perf_counter()
            vector, embedding = self.question_embedding(question)
            embedding_ms = (perf_counter() - start) * 1000
        if len(operations) > operation_budget:
            return {"status": "clarification", "message": "The bounded plan exceeds the remaining operation budget.", "options": []}
        if paper_bound and program and any(self.native.columns[self.native.aliases[s.column]]["paper_id"] != paper_bound
                                            for step in program.steps for s in step.selections):
            return {"status": "clarification", "message": "Numerical subquery escaped its reporting paper.", "options": []}
        from evidence_planner.revamp.presentation import compare_routes, operation_summary

        compiled_summary = [operation_summary(self, operation, index + 1) for index, operation in enumerate(operations)]
        results, traces, alternatives, comparisons = [], [], [], []
        planning_ms = 0
        alternative_comparison_ms = 0
        for index, operation in enumerate(operations):
            start = perf_counter()
            plans = self.plans(operation)
            selected = select_primary_plan(plans)
            planning_ms += (perf_counter() - start) * 1000
            try:
                result = self.execute(operation, selected["id"], vector)
            except ValueError as error:
                traces.append({'step': index + 1, 'label': stage_label(operation), 'plans': plans,
                    'selected': selected['id'], 'observed_ms': (perf_counter()-start)*1000,
                    'work': {}, 'vector_work': {}, 'execution_status': 'failed'})
                return {
                    "status": "clarification",
                    "message": str(error),
                    "query": query,
                    "options": [],
                    "resolution": info,
                    "steps": traces,
                    "alternatives": alternatives,
                    "comparisons": comparisons,
                    "compiled_summary": compiled_summary,
                }
            if request.get("measure_alternatives", False):
                comparison = compare_routes(self, operation, plans, selected['id'], result['signature'], vector,
                    step=index + 1, include_reference=request['include_reference_plans'])
                comparisons.append(comparison)
                alternative_comparison_ms += comparison['elapsed_ms']
                alternatives.extend({'step': index + 1, **measurement} for measurement in comparison['measurements']
                                    if measurement['plan'] != selected['id'] and measurement['status'] == 'ok')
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
                    "label": stage_label(operation),
                    "plans": plans,
                    "selected": selected["id"],
                    "compiled": compiled_summary[index],
                    "observed_ms": result["observed_ms"],
                    "work": result["work"],
                    "vector_work": result["vector_work"],
                }
            )
        result = merge(results)
        result["source_list_coverage"] = info.get("source_list_coverage", [])
        answer_context = self.explanatory_context(question, q, result, focused_query=scope.context_query) if scope.kind != "numerical" else {"elapsed_ms": 0}
        info["answer_context"] = answer_context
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
        chart_info, chart_images = {"status": "not_required", "elapsed_ms": 0}, []
        if request.get("synthesize", False) and scope.kind in {"semantic", "hybrid"}:
            chart_info, chart_images = self.chart_reader(self, question, q, result)
        info["chart_reading"] = chart_info
        start = perf_counter()
        if request.get("synthesize", False):
            try:
                answer = (
                    render_numerical(result)
                    if scope.kind == "numerical"
                    else self.chart_synthesizer(question, result, self.descriptor["generation_id"], chart_images)
                    if chart_images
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
        if answer is not None:
            from evidence_planner.revamp.chart_answering import qualify_chart_answer

            answer = qualify_chart_answer(answer, chart_info)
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
            "comparisons": comparisons,
            "compiled_summary": compiled_summary,
            "execution_flow": [
                {'id': 'resolve', 'label': 'Find sources and compile', 'elapsed_ms': resolution_ms},
                {'id': 'plan', 'label': 'Estimate candidate routes', 'elapsed_ms': planning_ms},
                {'id': 'execute', 'label': 'Execute selected database routes', 'elapsed_ms': result['observed_ms']},
                *([{'id': 'compare', 'label': 'Measure equivalent alternatives', 'elapsed_ms': alternative_comparison_ms}]
                  if comparisons else []),
                {'id': 'context', 'label': 'Prepare source evidence', 'elapsed_ms': answer_context['elapsed_ms'] + chart_info['elapsed_ms'] + condition_context_ms},
                {'id': 'answer', 'label': 'Write and check answer', 'elapsed_ms': synthesis_ms},
            ],
            "trace_mode": "completed_execution",
            "embedding": embedding,
            "answer": answer,
            "timing": {
                "resolution_ms": resolution_ms,
                "embedding_ms": embedding_ms,
                "answer_context_ms": answer_context["elapsed_ms"],
                "planning_ms": planning_ms,
                "alternative_comparison_ms": alternative_comparison_ms,
                "estimated_operator_ms": estimated_total_ms(traces),
                "condition_context_ms": condition_context_ms,
                "operator_ms": result["operator_ms"],
                "materialization_ms": result["materialization_ms"],
                "result_overhead_ms": result.get("result_overhead_ms", 0),
                "chart_reading_ms": chart_info["elapsed_ms"],
                "synthesis_ms": synthesis_ms,
                "total_ms": (perf_counter() - started) * 1000,
            },
            "qualification": QUALIFICATION
            + " Semantic compilation audits reduce errors; they are not an accuracy guarantee.",
            "cost_model": self.cost_model_info(),
        }


def estimated_total_ms(traces):
    estimates = [next((p.get("estimated_ms") for p in t["plans"] if p["id"] == t["selected"]), None)
                 for t in traces]
    return sum(estimates) if estimates and all(e is not None for e in estimates) else None


def merge(results):
    if len(results) == 1:
        return results[0]
    work, vector_work = Counter(), Counter()
    groups, numbers, evidence = [], {}, {}
    for r in results:
        work.update(r["work"])
        vector_work.update(r["vector_work"])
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
        "vector_work": dict(vector_work),
        **{k: sum(r[k] for r in results) for k in ("operator_ms", "materialization_ms", "observed_ms")},
        "result_overhead_ms": sum(r.get("result_overhead_ms", 0) for r in results),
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
