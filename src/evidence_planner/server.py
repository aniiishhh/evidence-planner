"""Local experiment API with generation-bound numerical result reuse.

The web interface uses these endpoints. /api/embed and /api/interpret can call Voyager; credentials
remain server-side. Bind to loopback and accept only same-origin requests.
"""

import hashlib
import json
import math
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter
from typing import Literal
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from pydantic import Field, ValidationError

from .analytical_access import ANALYTICAL_PLANS, execute_analytical
from .analytical_contracts import AnalyticalQuery
from .analytical_planner import AnalyticalPlanner, PlannerFacade
from .engine import SemanticQuery, UnifiedPlanner, plan_registry
from .executor import execute
from .hybrid import HybridQuery, PredicateTable, hybrid_execute
from .models import PLANS, Contract, Execution, Query
from .natural import InterpretRequest, interpret
from .planner import CostModel
from .storage import Store, prefix, segment


def runtime_planner(root, vector_manifest=None):
    """Activate separately completed, generation-bound planner evaluations."""
    from .planner import FEATURES

    root = Path(root)
    planner = UnifiedPlanner.from_artifacts(root / "artifacts", vector_manifest=vector_manifest)
    planner.calibration_provenance = {"numerical_hybrid": "development", "semantic": "development"}
    _activate_vector_evaluation(planner, root, vector_manifest)
    final = root / "artifacts/evaluation/v1"
    summary_path = final / "summary.json"
    if not summary_path.exists():
        return planner
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "complete":
        return planner
    model_bytes = (final / "models.json").read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != summary["model_sha256"]:
        raise ValueError("Completed evaluation does not match the runtime cost model")
    model = json.loads(model_bytes)
    for source, expected in model.get("implementation", {}).items():
        if source.startswith("src/evidence_planner/"):
            runtime = Path(__file__).with_name(Path(source).name)
            if hashlib.sha256(runtime.read_bytes()).hexdigest() != expected:
                raise ValueError("Planner implementation changed after frozen evaluation")
    planner.numerical = CostModel([model["numeric"][f] for f in FEATURES])
    planner.hybrid_report = model["hybrid"]
    planner.calibration_provenance.update(
        numerical_hybrid="frozen-template-and-seed-evaluation-v1",
        model_sha256=summary["model_sha256"],
        qualification=(
            "Numerical/hybrid costs use the frozen v1 evaluation. Semantic calibration: "
            + planner.calibration_provenance["semantic"]
            + ". Vector recall is distinct from source relevance and answer accuracy."
        ),
    )
    return _activate_reuse_evaluation(planner, root)


def _activate_reuse_evaluation(planner, root):
    from .reuse_planner import ReuseCosts, ReusePlanner

    final = root / "artifacts/evaluation/reuse-v1"
    if not (final / "summary.json").exists():
        return planner
    summary = json.loads((final / "summary.json").read_text())
    if summary.get("status") != "complete":
        return planner
    payload = (final / "model.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != summary["model_sha256"]:
        raise ValueError("Completed reuse evaluation does not match its runtime model")
    model = json.loads(payload)
    if model["base_model_sha256"] != planner.calibration_provenance.get("model_sha256"):
        raise ValueError("Reuse evaluation used another base numerical model")
    if hashlib.sha256((final / "workloads.json").read_bytes()).hexdigest() != model["workloads_sha256"]:
        raise ValueError("Reuse workload binding changed")
    if {(s["track"], s["size"]) for s in summary["strata"]} != {
        (t, n) for t in ("controlled", "source_shaped") for n in (10000, 50000)
    }:
        raise ValueError("Reuse evaluation strata are incomplete")
    for source, expected in model["implementation"].items():
        if source.startswith("src/evidence_planner/"):
            if (
                hashlib.sha256(Path(__file__).with_name(Path(source).name).read_bytes()).hexdigest()
                != expected
            ):
                raise ValueError("Reuse implementation changed after frozen evaluation")
    for stratum in summary["strata"]:
        path = final / "evaluation" / f"{stratum['track']}-{stratum['size']}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != stratum["report_sha256"]:
            raise ValueError("Reuse evaluation report changed")
        report = json.loads(path.read_text())
        if report["status"] != "complete" or report["binding"]["model_sha256"] != summary["model_sha256"]:
            raise ValueError("Reuse evaluation is incomplete or used another model")
    result = ReusePlanner.from_base(planner, ReuseCosts(model["coefficients"]))
    result.calibration_provenance.update(
        reuse="frozen-reuse-maintenance-evaluation-v1",
        reuse_model_sha256=summary["model_sha256"],
        reuse_qualification="Calibrated setup/payload-byte costs; probes and construction charged separately. Warm local reuse is not a free cold query.",
    )
    return result


def _activate_vector_evaluation(planner, root, manifest):
    final = root / "artifacts/evaluation/vector-v1"
    summary_path = final / "summary.json"
    if not manifest or not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text())
    if summary.get("status") != "complete":
        return
    payload = (final / "models.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != summary["models_sha256"]:
        raise ValueError("Completed vector evaluation does not match its runtime model")
    models = json.loads(payload)
    match = next(
        (t for t, r in models["tracks"].items() if r["index_manifest"]["sha256"] == manifest["sha256"]),
        None,
    )
    if match is None:
        return  # Same dimension is insufficient for same-index ANN quality claims.
    for source, expected in models["implementation"].items():
        if source.startswith("src/evidence_planner/"):
            if (
                hashlib.sha256(Path(__file__).with_name(Path(source).name).read_bytes()).hexdigest()
                != expected
            ):
                raise ValueError("Vector implementation changed after frozen evaluation")
    evaluation_path = final / "evaluation" / f"{match}.json"
    if hashlib.sha256(evaluation_path.read_bytes()).hexdigest() != summary["tracks"][match]["report_sha256"]:
        raise ValueError("Completed vector evaluation report changed")
    evaluation = json.loads(evaluation_path.read_text())
    if (
        evaluation.get("status") != "complete"
        or evaluation["binding"]["implementation"] != models["implementation"]
    ):
        raise ValueError("Vector evaluation is incomplete or used another implementation")
    workloads_path = final / "workloads.json"
    if hashlib.sha256(workloads_path.read_bytes()).hexdigest() != evaluation["binding"]["workloads_sha256"]:
        raise ValueError("Vector workload binding changed")
    if evaluation["binding"]["models_sha256"] != summary["models_sha256"]:
        raise ValueError("Vector evaluation used another model")
    generation = json.loads(workloads_path.read_text())["tracks"][match]
    for name, expected in generation["index_files_sha256"].items():
        if hashlib.sha256((root / generation["index"] / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Vector or ANN generation changed after evaluation")
    report = dict(models["tracks"][match], results=[r for r in evaluation["results"] if r["k"] == 5])
    calibrated = UnifiedPlanner(vector_report=report)
    planner.vector_report = calibrated.vector_report
    planner.ann_models = calibrated.ann_models
    planner.ann_training_source = calibrated.ann_training_source
    planner.calibration_provenance.update(
        semantic="frozen-authored-text-vector-evaluation-v1",
        vector_models_sha256=summary["models_sha256"],
        vector_index_sha256=manifest["sha256"],
        vector_qualification="Held-out authored query text, warm local cost/nearest-vector recall. Calibration mean recall is not a per-query guarantee or a source-quality judgment.",
    )


class RunRequest(Contract):
    dataset: Literal["mock", "fixture", "automatic"] = "mock"
    query: AnalyticalQuery | Query | SemanticQuery | HybridQuery
    all_plans: bool = True
    vector: list[float] | None = None
    query_model: str | None = None
    cache_result: bool = True


class EmbeddingRequest(Contract):
    question: str = Field(min_length=1, max_length=4000)


class SourceTableRunRequest(Contract):
    query: dict
    all_plans: bool = True


class AnswerRequest(Contract):
    question: str = Field(min_length=1, max_length=4000)
    paper_ids: list[str] | None = None


class ExperimentAPI:
    def __init__(
        self,
        stores,
        model,
        root,
        *,
        planner=None,
        vectors=None,
        predicates=None,
        provider_factory=None,
        method_links=None,
        source_tables=None,
        answerer=None,
    ):
        self.stores, self.model, self.root = stores, model, Path(root).resolve()
        self.planner = planner or UnifiedPlanner(numerical=model)
        self.analytical = AnalyticalPlanner.from_artifacts(self.root, stores)
        self.vectors, self.predicates = vectors, predicates or {}
        self.provider_factory = provider_factory
        self.method_links = method_links or {}
        self.source_tables = source_tables
        self.answerer = answerer
        self._catalog = None

    def interpret(self, request):
        from .provider import Voyager

        request = InterpretRequest.model_validate(request)
        needs_method_evidence = bool(re.search(
            r"\b(?:cite|architecture|hierarchical|composable|relabeling)\b|\b(?:source|method) evidence\b|\boutcome.memory\b",
            request.question, re.I,
        ))
        if self.source_tables and request.scope_choice is None and not needs_method_evidence:
            from .source_table_runtime import interpret_table

            table = interpret_table(
                request.question,
                self.catalog(),
                self.source_tables,
                self.root,
                self.provider_factory or Voyager,
            )
            if table is not None:
                return table
        result = interpret(
            request.question,
            self.catalog(),
            provider_factory=self.provider_factory or Voyager,
            scope_choice=request.scope_choice,
        )
        if result.get("request") and result["kind"] != "semantic":
            query = RunRequest.model_validate(result["request"]).query
            numeric = query.numerical if isinstance(query, HybridQuery) else query
            self.stores[result["request"]["dataset"]].validate(numeric)
        return result

    def answer(self, request):
        from .provider import Voyager

        request = AnswerRequest.model_validate(request)
        if self.answerer is None:
            raise ValueError("Mixed-evidence answering is unavailable on this server")
        api = (self.provider_factory or Voyager)(timeout=120)
        try:
            return self.answerer.answer(request.question, paper_ids=request.paper_ids, api=api)
        finally:
            api.close()

    def table_run(self, request):
        from .source_table_contracts import SourceTableQuery

        if self.source_tables is None:
            raise ValueError("Source table composition is unavailable")
        start = perf_counter()
        request = SourceTableRunRequest.model_validate(request)
        query = SourceTableQuery.model_validate(request.query)
        report = self.source_tables.run(self.stores["automatic"], query, compare=request.all_plans)
        codes = {"column_scans": "C01", "row_probes": "C02", "rank_then_project": "C03"}
        operators = {
            "column_scans": ["SourceColumns", "NativeColumnScan", "LiteralRowJoin", "ProjectCells"],
            "row_probes": ["SourceRows", "MetadataPostingProbes", "LiteralRowJoin", "ProjectCells"],
            "rank_then_project": ["NativeTopK", "LateRowProbes", "LiteralRowJoin", "ProjectCells"],
        }

        def result(execution):
            work = {}
            for child in execution["child_executions"]:
                for key, value in child["work"].items():
                    work[key] = work.get(key, 0) + value
            work["fetches"] = work.get("fetches", 0) + execution["outer_work"]["hydrations"]
            work["bytes_read"] = work.get("bytes_read", 0) + execution["outer_work"]["hydrated_bytes"]
            return dict(
                execution,
                plan=codes[execution["strategy"]],
                complete=True,
                work=work,
                coverage_reason=execution["qualification"],
            )

        selected = result(report["execution"])
        candidates = [
            dict(c, plan=codes[c["strategy"]], exact=True, operators=operators[c["strategy"]])
            for c in report["explain"]["candidates"]
        ]
        sources = {}
        for row in selected["rows"]:
            for cell in row["cells"].values():
                for claim in cell["claims"]:
                    raw = self.stores["automatic"].db.get(
                        prefix("entity", "evidence") + segment(claim["evidence_id"])
                    )
                    if raw:
                        sources[claim["id"]] = json.loads(raw)
        return dict(
            query=query.model_dump(),
            explain=dict(report["explain"], selected=selected["plan"], candidates=candidates),
            selected_result=selected,
            actual={
                selected["plan"]: selected,
                **{codes[k]: result(v) for k, v in report["alternatives"].items()},
            },
            source_evidence=sources,
            evidence=[],
            request_ms=(perf_counter() - start) * 1000,
            qualification=selected["qualification"],
        )

    def embed(self, request):
        from .provider import Voyager

        request = EmbeddingRequest.model_validate(request)
        if not self.vectors:
            raise ValueError("A vector generation must be built first")
        started = perf_counter()
        api = (self.provider_factory or Voyager)(timeout=120)
        try:
            vector, response = api.embed([request.question], model=self.vectors.manifest["model"])
            return {
                "vector": vector[0].tolist(),
                "model": self.vectors.manifest["model"],
                "replayed": response["replayed"],
                "original_request_ms": response["elapsed_ms"],
                "client_ms": (perf_counter() - started) * 1000,
            }
        finally:
            api.close()

    def catalog(self):
        # Index generations are immutable throughout this server's lifetime.
        if self._catalog is not None:
            return self._catalog
        datasets = {}
        for name, store in self.stores.items():
            groups = []
            for key, stats in store.stats.items():
                kind, scope, metric = [unquote(p) for p in key.rstrip("/").split("/")]
                groups.append(
                    {
                        "scope_type": kind,
                        "scope_id": scope,
                        "metric_id": metric,
                        "rows": stats["n"],
                        "modalities": stats["counts"]["modality"],
                    }
                )
                paper_ids = stats["counts"]["paper_id"]
                if len(paper_ids) == 1:
                    paper_id = next(iter(paper_ids))
                    paper = json.loads(store.db[prefix("entity", "paper") + segment(paper_id)])
                    groups[-1]["title"] = paper.get("title", scope)
                    groups[-1]["paper_id"] = paper_id
                context = store.db.get(
                    prefix("entity", f"{kind}_group" if kind == "reporting" else "comparison_scope")
                    + segment(scope)
                )
                if context:
                    context = json.loads(context)
                    groups[-1].update(
                        {
                            k: context[k]
                            for k in ("header", "context_axes", "table_index", "coverage")
                            if k in context
                        }
                    )
                label = groups[-1].get("title", scope)
                if groups[-1].get("header"):
                    label += " · " + groups[-1]["header"]
                for axis in groups[-1].get("context_axes", []):
                    label += f" · {axis['header']}: {axis['text']}"
                if name == "automatic":
                    row = next(store.scan(prefix("score", kind, scope, metric, "higher")), None)
                    if row:
                        observation = json.loads(store.get(row[1].decode()))
                        evidence = json.loads(
                            store.db[prefix("entity", "evidence") + segment(observation["evidence_id"])]
                        )
                        groups[-1]["source_page"] = evidence.get("page")
                        if evidence.get("page") is not None:
                            label += f" · page {evidence['page']}"
                groups[-1]["scope_label"] = label
                metric_record = json.loads(store.db[prefix("entity", "metric") + segment(metric)])
                groups[-1]["unit"] = metric_record.get("normalized_unit", metric_record.get("unit"))
                groups[-1]["direction"] = metric_record.get("direction", "higher")
                groups[-1]["metric_name"] = metric_record.get("name", metric)
                groups[-1]["base_metric"] = metric_record.get("base_metric", metric)
            # Two extracted regions on the same page can have the same header.
            # Region IDs are explicitly extraction indices, never invented paper labels.
            labels = {}
            for group in groups:
                labels.setdefault(group["scope_label"], set()).add(group["scope_id"])
            for group in groups:
                if len(labels[group["scope_label"]]) > 1 and "table_index" in group:
                    group["scope_label"] += f" · source region {group['table_index']}"
            datasets[name] = {"groups": groups, "manifest": json.loads(store.db[b"meta/manifest"])}
        manifest = self.root / "data/corpus/manifest.json"
        papers = json.loads(manifest.read_text())["papers"] if manifest.exists() else []
        extraction_report = self.root / "artifacts/extraction-corpus.json"
        extractions = json.loads(extraction_report.read_text()) if extraction_report.exists() else []
        self._catalog = {
            "datasets": datasets,
            "plans": plan_registry(),
            "planner_calibration": PlannerFacade(self.planner, self.analytical).calibration_provenance,
            "reuse_policy": "Complete numerical results may populate a generation/policy-bound cache after execution when calibrated reuse is active and cache_result is true. Population costs are separate from chosen execution and included in request time.",
            "vector_index": self.vectors.manifest if self.vectors else None,
            "predicate_policies": {
                name: {
                    "predicate_id": p.predicate_id,
                    "generation": p.generation,
                    "provenance": p.provenance,
                    "decisions": {
                        decision: sum(e["decision"] == decision for e in p.entries.values())
                        for decision in ("true", "false", "unknown")
                    },
                }
                for name, p in self.predicates.items()
            },
            "papers": [
                {k: p.get(k) for k in ("paper_id", "title", "topic", "pages", "split", "abstract_url")}
                for p in papers
            ],
            "extraction": {
                "complete_papers": sum(r["status"] == "complete" for r in extractions),
                **{
                    field: sum(r.get(field, 0) for r in extractions if r["status"] == "complete")
                    for field in ("tables", "pictures", "crops", "numeric_candidates")
                },
            },
            "qualification": "Live single-request local measurements. Curated synthetic regimes; extraction/source truth and final held-out evaluation remain separate.",
        }
        if self.answerer:
            self._catalog["mixed_evidence_answering"] = {
                "status": "ready",
                "units_count": len(self.answerer.unit_store.records),
                "endpoint": "POST /api/answer",
                "qualification": "Cost-planned exact retrieval with literal source quotes and model-reviewed support.",
            }
        return self._catalog

    def run(self, request):
        start = perf_counter()
        request = RunRequest.model_validate(request)
        if request.dataset not in self.stores:
            raise ValueError("Dataset generation has not been built")
        store, q = self.stores[request.dataset], request.query
        policy = self.predicates.get(request.dataset)
        run = PlannerFacade(self.planner, self.analytical).run(
            q,
            store=store,
            vectors=self.vectors,
            predicates=policy,
            vector=request.vector,
            query_model=request.query_model,
        )
        explain, selected = run["explain"], run["execution"]
        selected_key = selected["plan"] + (":" + selected["join"] if isinstance(q, HybridQuery) else "")
        if isinstance(q, SemanticQuery) and selected["plan"] in ("P07", "P08"):
            field = "ef_search" if selected["plan"] == "P07" else "nprobe"
            selected_key += f":{field}={selected['parameters'][field]}"
        actual = {selected_key: selected}
        if request.all_plans:
            if isinstance(q, AnalyticalQuery):
                keys = (
                    "ids",
                    "witness_ids",
                    "exact_rational",
                    "has_more",
                    "next_cursor",
                    "unit",
                    "arithmetic_status",
                )
                for p in ANALYTICAL_PLANS:
                    if p == selected["plan"]:
                        continue
                    r = execute_analytical(store, q, p)
                    if any(r.get(key) != selected.get(key) for key in keys):
                        raise RuntimeError("Analytical plan disagreement: no answer may be displayed")
                    actual[p] = r
            elif isinstance(q, Query):
                numerical_plans = [p for p, spec in PLANS.items() if spec.supports(q)]
                numerical_plans += [c["plan"] for c in explain["candidates"] if c["plan"] in ("P11", "P12")]
                for p in numerical_plans:
                    if p != selected["plan"]:
                        r = execute(store, q, p).model_dump()
                        same_value = r["value"] == selected["value"]
                        if (
                            q.operation == "aggregate"
                            and q.aggregate in ("sum", "mean")
                            and r["value"] is not None
                            and selected["value"] is not None
                        ):
                            same_value = math.isclose(
                                r["value"], selected["value"], rel_tol=1e-12, abs_tol=1e-7
                            )
                        if r["ids"] != selected["ids"] or not same_value:
                            raise RuntimeError("Plan disagreement: no answer may be displayed")
                        if (
                            r.get("witness_ids")
                            and selected.get("witness_ids")
                            and r["witness_ids"] != selected["witness_ids"]
                        ):
                            raise RuntimeError("Extreme-value source witnesses disagree")
                        actual[p] = r
            elif isinstance(q, HybridQuery):
                for plan in ("P09", "P10"):
                    for join in ("index_nested_loop", "hash_semijoin"):
                        key = f"{plan}:{join}"
                        if key not in actual:
                            r = hybrid_execute(store, q, policy, plan, join=join)
                            if r["ids"] != selected["ids"]:
                                raise RuntimeError("Hybrid plan disagreement")
                            actual[key] = r
            else:
                for plan in ("P05", "P06"):
                    if plan not in actual:
                        actual[plan] = self.vectors.search(
                            request.vector, filters=q.filters, k=q.k, plan=plan
                        )
                for candidate in explain["candidates"]:
                    plan = candidate["plan"]
                    if plan not in ("P07", "P08"):
                        continue
                    field = "ef_search" if plan == "P07" else "nprobe"
                    key = f"{plan}:{field}={candidate['parameters'][field]}"
                    if key not in actual:
                        actual[key] = self.vectors.search(
                            request.vector,
                            filters=q.filters,
                            k=q.k,
                            plan=plan,
                            mode=q.mode,
                            **candidate["parameters"],
                        )
                reference_ids = [h["id"] for h in actual["P05"]["hits"]]
                if any(
                    r["complete"] and [h["id"] for h in r["hits"]] != reference_ids for r in actual.values()
                ):
                    raise RuntimeError("Exact vector plan disagreement")
                truth = {h["id"] for h in actual["P05"]["hits"]}
                for result in actual.values():
                    result["recall_vs_exact"] = (
                        len({h["id"] for h in result["hits"]} & truth) / len(truth) if truth else 1
                    )
        hydration_start = perf_counter()
        evidence, histogram = [], []
        if isinstance(q, SemanticQuery):
            evidence = [self.vectors.record(h["id"]) for h in selected["hits"]]
        else:
            for oid in selected["ids"] or selected.get("witness_ids", []):
                row = json.loads(store.get(oid))
                config = json.loads(
                    store.db[prefix("entity", "method_configuration") + segment(row["configuration_id"])]
                )
                source = json.loads(store.db[prefix("entity", "evidence") + segment(row["evidence_id"])])
                method = json.loads(store.db[prefix("entity", "method") + segment(config["method_id"])])
                evidence.append(
                    {"observation": row, "configuration": config, "method": method, "source": source}
                )
                if request.dataset == "automatic" and row["configuration_id"] in self.method_links:
                    linked = self.method_links[row["configuration_id"]]
                    answer = linked["answer"]
                    evidence[-1]["method_link"] = {
                        "decision": answer["decision"],
                        "reason": answer["reason"],
                        "quote": answer.get("quote") if answer["decision"] != "unknown" else None,
                        "attribution_quote": answer.get("attribution_quote")
                        if answer["decision"] != "unknown"
                        else None,
                        "source_links": answer["source_links"],
                        "validation_warnings": answer.get("validation_warnings", []),
                        "qualification": "Automatic source interpretation with checked literal quotes; semantic truth is unverified.",
                    }
            numeric = q.numerical if isinstance(q, HybridQuery) else q
            stats = store.stats[store.group(numeric)]
            histogram = [
                {"n": b["n"], "matches": {f: b["counts"][f].get(v, 0) for f, v in numeric.filters.items()}}
                for b in stats["rank_bins"]
            ]
        hydration_ms = (perf_counter() - hydration_start) * 1000
        reuse = {"status": "not_applied", "population_ms": 0.0}
        from .reuse import available, populate_cache
        from .reuse_planner import ReusePlanner

        if isinstance(q, AnalyticalQuery):
            reuse["status"] = "inapplicable_analytical_contract"
        elif isinstance(q, Query) and isinstance(self.planner, ReusePlanner):
            if selected["plan"] == "P12":
                reuse["status"] = "hit"
            elif available(store, q, "P12"):
                reuse["status"] = "present_but_bypassed_by_cost"
            elif request.cache_result:
                population_start = perf_counter()
                populate_cache(store, q, Execution.model_validate(selected))
                reuse = {
                    "status": "populated_after_complete_execution",
                    "population_ms": (perf_counter() - population_start) * 1000,
                }
            else:
                reuse["status"] = "population_disabled"
        return {
            "query": q.model_dump(),
            "query_kind": explain["kind"],
            "explain": explain,
            "actual": actual,
            "evidence": evidence,
            "selected_result": selected,
            "hydration_ms": hydration_ms,
            "reuse": reuse,
            "request_ms": (perf_counter() - start) * 1000,
            "rank_histogram": histogram,
            "qualification": "Actual single-request execution; compare robust benchmark medians separately. "
            "Vector exactness refers to stored vectors; hybrid exactness refers to its frozen policy. No live inference is performed.",
        }

    def crop(self, dataset, observation_id):
        if dataset in ("unit", "evidence_unit"):
            crop_path = (self.root / observation_id).resolve()
            if not crop_path.exists() or not crop_path.is_relative_to(self.root / "data/extracted") or crop_path.suffix != ".png":
                if self.answerer and observation_id in self.answerer.unit_records_by_id:
                    u = self.answerer.unit_records_by_id[observation_id]
                    if u.get("crop"):
                        crop_path = (self.root / u["crop"]).resolve()
            if not crop_path.exists() or not crop_path.is_relative_to(self.root / "data/extracted"):
                raise ValueError("Evidence crop unavailable")
            return crop_path.read_bytes()
        if dataset not in self.stores:
            raise ValueError("Unknown dataset")
        store = self.stores[dataset]
        row = json.loads(store.get(observation_id))
        evidence = json.loads(store.db[prefix("entity", "evidence") + segment(row["evidence_id"])])
        if "crop" not in evidence:
            raise ValueError("No automatic crop available for this evidence")
        path = (self.root / evidence["crop"]).resolve()
        if not path.is_relative_to(self.root / "data/extracted") or path.suffix != ".png":
            raise ValueError("Invalid evidence crop location")
        raw = path.read_bytes()
        if evidence.get("crop_sha256") and hashlib.sha256(raw).hexdigest() != evidence["crop_sha256"]:
            raise ValueError("Source crop changed after publication")
        return raw


def make_handler(api):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, payload, mime="application/json; charset=utf-8"):
            raw = (
                json.dumps(payload, ensure_ascii=False).encode()
                if mime.startswith("application/json")
                else payload
            )
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def allowed(self):
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if (
                self.headers.get("Host") not in hosts
                or origin
                and origin not in {f"http://{h}" for h in hosts}
            ):
                self.send(403, {"error": "Same-origin loopback access required"})
                return False
            return True

        def do_GET(self):
            if not self.allowed():
                return
            parsed = urlparse(self.path)
            if parsed.path == "/api/catalog":
                self.send(200, api.catalog())
            elif parsed.path == "/api/crop":
                params = parse_qs(parsed.query)
                try:
                    self.send(200, api.crop(params["dataset"][0], params["id"][0]), "image/png")
                except (KeyError, ValueError, OSError):
                    self.send(404, {"error": "Evidence crop unavailable"})
            elif parsed.path in ("/", "/app.js", "/style.css"):
                name = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}[parsed.path]
                path = getattr(api, "asset_directory", Path(__file__).parent / "web") / name
                if path.exists():
                    mime = {
                        "index.html": "text/html; charset=utf-8",
                        "app.js": "text/javascript; charset=utf-8",
                        "style.css": "text/css; charset=utf-8",
                    }[name]
                    self.send(200, path.read_bytes(), mime)
                else:
                    self.send(
                        200, {"status": "API ready", "catalog": "/api/catalog", "query": "POST /api/run"}
                    )
            else:
                self.send(404, {"error": "Route not found"})

        def do_POST(self):
            if not self.allowed():
                return
            if self.path not in ("/api/run", "/api/embed", "/api/interpret", "/api/table-run", "/api/answer"):
                self.send(404, {"error": "Route not found"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Expected a JSON body of at most 64 KiB")
                request = json.loads(self.rfile.read(size))
                endpoint = {
                    "/api/embed": api.embed,
                    "/api/interpret": api.interpret,
                    "/api/run": api.run,
                    "/api/table-run": api.table_run,
                    "/api/answer": api.answer,
                }
                self.send(200, endpoint[self.path](request))
            except (ValueError, ValidationError, KeyError) as e:
                self.send(400, {"error": str(e)})
            except (RuntimeError, httpx.HTTPError):
                if self.path in ("/api/embed", "/api/interpret", "/api/answer"):
                    self.send(502, {"error": "Voyager language request failed. Retry shortly."})
                else:
                    self.send(500, {"error": "Execution failed; inspect local diagnostics"})

    return Handler


def serve(port=8765, *, warm_ann=False, legacy=False):
    if not legacy:
        from .revamp.grounded_runtime import serve_evidence

        if warm_ann:
            raise ValueError("--warm-ann applies to --legacy; the pilot uses exact vector access")
        return serve_evidence(port)
    root = Path.cwd()
    stores = {}
    candidates = {"fixture": root / "data/indexes/pilot-v2", "mock": root / "data/indexes/mock-v2-911"}
    automatic = root / "artifacts/automatic-corpus.json"
    if not automatic.exists():
        automatic = root / "artifacts/automatic-pilot.json"
    if automatic.exists():
        candidates["automatic"] = root / json.loads(automatic.read_text())["index"]
    try:
        for name, path in candidates.items():
            if path.exists():
                stores[name] = Store(path)
        from .vectors import VectorStore

        text_report = root / "artifacts/semantic-corpus.json"
        if not text_report.exists():
            text_report = root / "artifacts/semantic-pilot.json"
        vectors = VectorStore(json.loads(text_report.read_text())["index"]) if text_report.exists() else None
        if warm_ann and vectors:
            print(json.dumps({"ann_preload_ms": vectors.preload_ann()}), flush=True)
        policies = {}
        mock_policy = root / "data/cache/predicates/mock-911-hierarchy-v2.json"
        if mock_policy.exists():
            policies["mock"] = PredicateTable(mock_policy)
        live_policy = root / "artifacts/semantic-predicates-pilot.json"
        if live_policy.exists():
            gen = json.loads(live_policy.read_text())["generation"]
            policies["fixture"] = PredicateTable(root / f"data/cache/predicates/pilot-{gen}.json")
        method_links = {}
        if "automatic" in stores and vectors:
            from .method_policy_runtime import verified_method_policy

            automatic_policy, method_links = verified_method_policy(
                root, stores["automatic"], vectors.manifest
            )
            if automatic_policy:
                policies["automatic"] = automatic_policy
        for name, policy in policies.items():
            if name in stores:
                policy.attach(stores[name])
        planner = runtime_planner(root, vectors.manifest if vectors else None)
        from .source_table_runtime import load_source_tables

        source_tables = (
            load_source_tables(root, stores["automatic"], planner.numerical)
            if "automatic" in stores
            else None
        )
        answerer = None
        units_report = root / "artifacts/evidence-units-corpus.json"
        manifest_path = root / "data/corpus/manifest.json"
        if units_report.exists() and text_report.exists() and manifest_path.exists():
            from .answering import MixedEvidenceAnswerer

            manifest_papers = {p["paper_id"]: p for p in json.loads(manifest_path.read_text())["papers"]}
            answerer = MixedEvidenceAnswerer(
                json.loads(text_report.read_text())["index"],
                json.loads(units_report.read_text())["index"],
                manifest_papers,
                root=root,
            )
        api = ExperimentAPI(
            stores,
            planner.numerical,
            root,
            planner=planner,
            vectors=vectors,
            predicates=policies,
            method_links=method_links,
            source_tables=source_tables,
            answerer=answerer,
        )
        server = HTTPServer(("127.0.0.1", port), make_handler(api))
        print(f"Evidence planner: http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
    finally:
        for store in stores.values():
            store.close()
