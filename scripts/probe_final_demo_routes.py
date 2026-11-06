"""Bounded offline route discovery using frozen programs and cached vectors."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import faiss
import numpy as np

from evidence_planner.revamp import native_costs
from evidence_planner.revamp.grounded_query import Step
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.source_adapter import digest, sha
from evidence_planner.text_indexing import atomic_json


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "artifacts/revamp/estimator-choice-v2/samples.json"
OUT = ROOT / "artifacts/revamp/final-demo-v1/route-discovery.json"
REPORT = ROOT / "artifacts/revamp/final-demo-v1/route-discovery.md"

# One representative of each useful numerical operation, and source/corpus
# scope contrasts from the already-compared planner extension. The IDs choose
# workloads only; every eligible primary route is still measured and no route
# is forced in runtime policy.
NUMERICAL_OPERATION_ORDER = (
    "lookup",
    "count",
    "mean",
    "min",
    "max",
    "percentage_point_change",
)
SEMANTIC_PROBES = (
    "ROUTE-NL-01:op1",  # broad discovery with an old metadata shortlist
    "ROUTE-NL-03:op1",  # broad planning evidence with an old shortlist
    "2606.10423v1:text:0:op2",  # one-paper passage retrieval
    "2606.10423v1:text:1:op1",  # one-paper region retrieval
)
HYBRID_PROBES = (
    "ROUTE-NL-07:op1",  # named-paper linked evidence
    "ROUTE-NL-08:op1",  # another named-paper linked evidence case
    "ROUTE-NL-10:op1",  # broad linked evidence with an old shortlist
    "ROUTE-NL-11:op1",  # second broad linked evidence case
)


def canonical_sha(value):
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


def summarize_probes(cases):
    route_samples = defaultdict(list)
    route_wins = Counter()
    selected = Counter()
    equivalents = 0
    for case in cases:
        if case["equivalent_outputs"]:
            equivalents += 1
        for route, outcome in case["outcomes"].items():
            if outcome["status"] != "ok":
                continue
            route_samples[route].append(outcome["observed_ms"])
            if route == case["estimated_choice"]:
                selected[route] += 1
        observed = {
            route: outcome["observed_ms"]
            for route, outcome in case["outcomes"].items()
            if outcome["status"] == "ok"
        }
        if observed:
            fastest = min(observed, key=lambda route: (observed[route], route))
            route_wins[fastest] += 1
    return {
        "logical_probes": len(cases),
        "equivalent_output_probes": equivalents,
        "selected_route_counts": dict(sorted(selected.items())),
        "measured_fastest_counts_single_sample": dict(sorted(route_wins.items())),
        "route_observations": {
            route: {"count": len(samples), "median_ms": median(samples)}
            for route, samples in sorted(route_samples.items())
        },
    }


def markdown(report):
    lines = [
        "# Final demo route discovery",
        "",
        report["protocol"],
        "",
        f"- Logical probes: {report['summary']['logical_probes']}.",
        f"- Equivalent outputs: {report['summary']['equivalent_output_probes']}/{report['summary']['logical_probes']}.",
        f"- Single-sample measured fastest routes: `{json.dumps(report['summary']['measured_fastest_counts_single_sample'], sort_keys=True)}`.",
        "- Single execution per candidate route; timing winners are descriptive and not an accuracy claim.",
        "",
        "| Probe | Scope | Eligible vectors | Route | Estimate (ms) | Observed (ms) | Equal output |",
        "| --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for case in report["cases"]:
        for route, outcome in case["outcomes"].items():
            if outcome["status"] != "ok":
                observed, equal = outcome.get("error", "error"), "no"
            else:
                observed = f"{outcome['observed_ms']:.3f}"
                equal = "yes" if case["equivalent_outputs"] else "no"
            estimate = outcome.get("estimated_ms")
            estimate_text = "" if estimate is None else f"{estimate:.3f}"
            lines.append(
                f"| `{case['probe_id']}` | {case['scope_mode']} | {case['eligible_vectors']} | "
                f"{route} | {estimate_text} | {observed} | {equal} |"
            )
    lines += [
        "",
        "Route estimates come from the loaded frozen `context_calibrated_prior_log` model. Corpus-scope cases replay their original cached question vector while clearing only the catalog shortlist's paper/region filters, matching the explicit broad-discovery contract. N_SCAN and P05_SCAN/P06_SCAN timings remain in the saved accuracy-routing audit; this primary-route pass avoids slow scan baselines.",
        "",
        "The query vectors and programs are frozen artifacts from `artifacts/revamp/accuracy-routing-v2/paired`; no embedding or answer provider call was made.",
    ]
    return "\n".join(lines) + "\n"


def main():
    sample_report = json.loads(SAMPLE_PATH.read_text())
    rows = sample_report["rows"]
    by_id = {row["id"]: row for row in rows}

    # Pick one distinct saved question/source for each operation. Stable IDs and
    # source structure determine the sample; answer grades and route outcomes do not.
    numeric_rows = [
        row
        for row in rows
        if row["type"] == "Step"
        and row.get("state") == "warm"
        and not row.get("error")
        and {plan["id"] for plan in row["plans"]} >= {"N_POST", "N_ORDER", "N_SCAN"}
    ]
    chosen_numeric = []
    seen_questions, seen_sources = set(), set()
    for operation in NUMERICAL_OPERATION_ORDER:
        candidates = sorted(
            (row for row in numeric_rows if row["query"]["operation"] == operation),
            key=lambda row: digest(["final-demo-numeric", operation, row["id"]]),
        )
        candidate = next(
            (
                row
                for row in candidates
                if row["question_id"] not in seen_questions
                and row["group"] not in seen_sources
            ),
            None,
        )
        if candidate is None:
            raise ValueError(f"No saved complete route comparison for {operation}")
        chosen_numeric.append(candidate)
        seen_questions.add(candidate["question_id"])
        seen_sources.add(candidate["group"])

    chosen_rows = [*chosen_numeric]
    for probe_id in (*SEMANTIC_PROBES, *HYBRID_PROBES):
        if probe_id not in by_id:
            raise ValueError(f"Frozen route probe is missing: {probe_id}")
        chosen_rows.append(by_id[probe_id])

    api = EvidenceAPI(ROOT, verify=True)
    cases = []
    try:
        if not api.cost_model:
            raise RuntimeError("The frozen native cost model did not load for this physical identity")
        identity = native_costs.identity(api)
        if api.cost_model.get("identity") != identity:
            raise RuntimeError("Loaded cost model and current physical identity disagree")
        if api.descriptor["generation_id"] != sample_report.get("rows", [{}])[0].get("generation_id", api.descriptor["generation_id"]):
            # Existing sample records do not all carry a generation ID; query
            # vectors are checked below against the active vector dimension.
            raise RuntimeError("Saved route samples belong to another source generation")

        for row in chosen_rows:
            vector_path = ROOT / row["vector_path"]
            vector = None
            if row["vector_key"] is not None:
                with np.load(vector_path, allow_pickle=False) as vectors:
                    vector = np.asarray(vectors[row["vector_key"]], dtype="float32")
                if vector.shape != (api.vectors.vectors.shape[1],):
                    raise ValueError(f"Cached vector shape mismatch for {row['id']}")

            if row["type"] == "Step":
                q = Step.model_validate(row["query"])
                family = "numerical"
                scope_mode = "source"
                routes = ["N_POST", "N_ORDER"]
            else:
                q = RetrievalQuery.model_validate(row["query"])
                family = q.kind
                broad = row["id"] in SEMANTIC_PROBES[:2] or row["id"] in HYBRID_PROBES[2:]
                scope_mode = "corpus" if broad else "selected_sources"
                if broad:
                    # This is the natural broad-scope probe for the compiler
                    # fix: retain requested content labels but remove the
                    # shortlist as an executable paper/region restriction.
                    q = q.model_copy(update={"paper_ids": (), "region_ids": ()})
                routes = ["P05", "P06"] if q.kind == "semantic" else ["P05_POST", "P06_POST"]

            plans = api.plans(q)
            plan_by_id = {plan["id"]: plan for plan in plans}
            unavailable = [route for route in routes if route not in plan_by_id or not plan_by_id[route]["eligible"]]
            if unavailable:
                raise ValueError(f"Requested route candidates are not eligible for {row['id']}: {unavailable}")
            estimate_key = lambda plan: (plan["estimated_cost_units"], plan["id"])
            estimated_choice = min((plan for plan in plans if plan["eligible"]), key=estimate_key)["id"]

            outcomes, signatures = {}, []
            # Stable per-case route order avoids systematically placing one
            # candidate first without creating a route rotation policy.
            ordered_routes = sorted(routes, key=lambda route: digest([row["id"], route]))
            for route in ordered_routes:
                plan = plan_by_id[route]
                try:
                    result = api.execute(q, route, vector)
                    signature_sha = canonical_sha(result["signature"])
                    signatures.append(signature_sha)
                    outcomes[route] = {
                        "status": "ok",
                        "estimated_cost_units": plan["estimated_cost_units"],
                        "estimated_ms": plan.get("estimated_ms"),
                        "observed_ms": result["observed_ms"],
                        "signature_sha256": signature_sha,
                        "work": result["work"],
                        "vector_work": result["vector_work"],
                    }
                except Exception as error:  # Save every failure; never retry selectively.
                    outcomes[route] = {
                        "status": "error",
                        "estimated_cost_units": plan["estimated_cost_units"],
                        "estimated_ms": plan.get("estimated_ms"),
                        "error": f"{type(error).__name__}: {str(error)[:300]}",
                    }
            eligible_vectors = None
            if isinstance(q, RetrievalQuery):
                eligible_vectors = len(api.eligible_vectors(q))
            cases.append(
                {
                    "probe_id": row["id"],
                    "question_id": row["question_id"],
                    "question": row["query"].get("question", ""),
                    "family": family,
                    "scope_mode": scope_mode,
                    "source_sample_split": row["split"],
                    "source_sample_group": row["group"],
                    "source_program_sha256": canonical_sha(row["query"]),
                    "cached_vector": None if row["vector_key"] is None else {
                        "path": row["vector_path"], "key": row["vector_key"], "sha256": sha(vector_path)
                    },
                    "query_scope": {
                        "paper_count": len(getattr(q, "paper_ids", ())),
                        "region_count": len(getattr(q, "region_ids", ())),
                        "labels": list(getattr(q, "labels", ())),
                    },
                    "eligible_vectors": eligible_vectors,
                    "routes_measured": ordered_routes,
                    "estimated_choice": estimated_choice,
                    "equivalent_outputs": bool(signatures) and len(set(signatures)) == 1 and len(signatures) == len(routes),
                    "outcomes": outcomes,
                }
            )
            print(json.dumps({"probe_done": len(cases), "probe_id": row["id"], "routes": ordered_routes}), flush=True)

        report = {
            "protocol": "One verified EvidenceAPI reused for all local executions. Frozen real corpus programs and their cached query vectors are loaded from accuracy-routing-v2. Six numerical operations, four semantic scope regimes, and four hybrid source/corpus cases; every primary route eligible for each logical query is executed once. No scan references, embedding, chat, answer, paid provider calls, retries, route quotas, or route overrides. Broad cases clear only their old catalog shortlist's paper_ids/region_ids to measure the explicit corpus-discovery scope; requested labels and exact query vectors stay fixed. Results are per-route operator time, not end-to-end answer latency.",
            "sources": {
                "paired_manifest_sha256": sha(ROOT / "artifacts/revamp/accuracy-routing-v2/paired/manifest.json"),
                "paired_complete_sha256": sha(ROOT / "artifacts/revamp/accuracy-routing-v2/paired/complete.json"),
                "sample_manifest_sha256": sha(SAMPLE_PATH),
                "saved_estimator_forward_sha256": sha(ROOT / "artifacts/revamp/estimator-choice-v2/forward-report.json"),
                "saved_accuracy_route_audit_sha256": sha(ROOT / "docs/results/accuracy-routing-audit-v2.json"),
            },
            "runtime": {
                "generation_id": api.descriptor["generation_id"],
                "native_index_identity": api.native_index.identity,
                "native_cost_identity": identity,
                "cost_model_identity": api.cost_model["identity"],
                "cost_model_family": api.cost_model["model_family"],
                "machine": platform.machine(),
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "faiss": faiss.__version__,
                "faiss_threads": faiss.omp_get_max_threads(),
                "startup_ms": api.startup["catalog_ms"],
                "startup_note": api.startup["note"],
            },
            "case_selection": {
                "numerical_operations": list(NUMERICAL_OPERATION_ORDER),
                "semantic_probe_ids": list(SEMANTIC_PROBES),
                "hybrid_probe_ids": list(HYBRID_PROBES),
                "answers_or_route_winners_used_for_selection": False,
            },
            "cases": cases,
            "summary": summarize_probes(cases),
            "qualifications": [
                "Broad-scope cases are direct physical replay probes built from natural saved discovery questions; the source compiler output remains separately preserved in the paired run artifacts.",
                "A one-sample fastest route is descriptive. Prior repeated frozen route audits are retained as supporting timing evidence.",
                "N_SCAN, P05_SCAN and P06_SCAN are not remeasured here. Their prior multi-case audit timings remain the evidence for keeping N_SCAN as a reference and hiding both scan joins from primary UI.",
            ],
        }
        atomic_json(OUT, report)
        REPORT.write_text(markdown(report))
        print(json.dumps({"summary": report["summary"], "json": str(OUT), "markdown": str(REPORT)}, indent=2), flush=True)
    finally:
        api.close()


if __name__ == "__main__":
    main()
