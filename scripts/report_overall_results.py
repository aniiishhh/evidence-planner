"""Consolidate current QA, actual route ledger and clearly separated cost studies."""

import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from refresh_estimator import summary

from evidence_planner.revamp.source_adapter import digest, read, sha

ROOT = Path("artifacts/revamp/overall-qa-v1")
KINDS = {
    "numerical": "Numerical",
    "method": "Methods / explanations",
    "figure_context": "Figure captions / context",
    "visual_chart": "Charts / visual evidence",
    "multi_source": "Cross-paper / multi-source",
    "pilot_control": "Mixed pilot controls",
}
ROUTES = {
    "N_SCAN": "Scan canonical source records, filter, compute exact results",
    "N_POST": "Read source-column postings, filter, compute exact results",
    "N_ORDER": "Use the decimal covering/ordered index for eligible numeric columns",
    "P05": "Filter paper/region/label metadata first, then exact FAISS subset search",
    "P06": "Exact global FAISS search, then filter metadata",
    "P05_POST": "Subset vector search followed by a source-posting measurement join",
    "P05_SCAN": "Subset vector search followed by a measurement scan join",
    "P06_POST": "Global vector search/filter followed by a source-posting measurement join",
    "P06_SCAN": "Global vector search/filter followed by a measurement scan join",
}


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else "—"


def table(headers, rows):
    def clean(x):
        return str(x).replace("|", "\\|").replace("\n", " ")

    return [
        "| " + " | ".join(map(clean, headers)) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *["| " + " | ".join(map(clean, row)) + " |" for row in rows],
        "",
    ]


def prediction_summary(steps):
    pairs = []
    for s in steps:
        p = next((p for p in s.get("plans", []) if p["id"] == s["selected"]), {})
        pred, actual = p.get("estimated_ms"), s.get("observed_ms")
        if pred and actual and pred > 0 and actual > 0:
            pairs.append((pred, actual))
    factors = [max(p / a, a / p) for p, a in pairs]
    return {
        "operations": len(pairs),
        "median_factor": median(factors) if factors else None,
        "p95_factor": float(np.percentile(factors, 95)) if factors else None,
        "within_2x": sum(f <= 2 for f in factors),
        "median_absolute_error_ms": median(abs(p - a) for p, a in pairs) if pairs else None,
    }


def main():
    read(ROOT / "complete.json")
    manifest = read(ROOT / "manifest.json")
    if any(sha(p) != v for p, v in manifest["code"].items()):
        raise ValueError("Runtime changed after evaluation")
    chart_report = read("docs/results/curated-chart-v1.json")
    chart_rows = {r["id"]: r for r in chart_report["rows"]}
    questions = manifest["questions"] + read("data/revamp/corpus-v1/qa/chart-demo-v1.json")["questions"]
    rows, judge_calls = [], []
    for q in questions:
        chart = q["kind"] == "visual_chart"
        path = (
            Path("artifacts/revamp/curated-chart-v1/engine") / (q["id"] + ".json")
            if chart
            else ROOT / "engine" / (digest(q["id"])[:20] + ".json")
        )
        saved = read(path)
        assert saved["id"] == q["id"] and saved["question"] == q["question"]
        if chart:
            assessment = {
                "grade": chart_rows[q["id"]]["grade"],
                "explanation": chart_rows[q["id"]]["assessment"],
                "failure_stage": "none" if chart_rows[q["id"]]["grade"] == "complete" else "synthesis",
            }
        else:
            judged = read(ROOT / "judgments" / path.name)
            assert judged["prediction_sha256"] == sha(path)
            assessment = judged["assessment"]
            judge_calls.extend(judged["model_calls"])
        response = saved["response"]
        main_counts = Counter(step["selected"] for step in response.get("steps", []))
        if chart:
            auxiliary = Counter(
                info["semantic_fallback"]["selected"]
                for info in response.get("resolution", {}).get("catalog_retrieval", [])
                if info.get("semantic_fallback", {}).get("status") == "ok"
                and not info["semantic_fallback"].get("cached", False)
            )
        else:
            captured = Counter(op["selected"] for op in saved["operations"])
            assert not (main_counts - captured), "Returned steps missing from captured dispatches"
            auxiliary = captured - main_counts
        rows.append(
            {
                "id": q["id"],
                "kind": q["kind"],
                "question": q["question"],
                "assessment": assessment,
                "status": response.get("status"),
                "message": response.get("message"),
                "answer_status": response.get("answer", {}).get("status"),
                "answer_sentences": response.get("answer", {}).get("sentences", []),
                "steps": [
                    {key: step[key] for key in ("step", "label", "selected", "observed_ms") if key in step}
                    | {
                        "plans": [
                            {key: plan[key] for key in ("id", "eligible", "estimated_ms") if key in plan}
                            for plan in step.get("plans", [])
                        ]
                    }
                    for step in response.get("steps", [])
                ],
                "auxiliary_route_counts": dict(auxiliary),
                "seconds": saved["wall_ms"] / 1000,
                "timing": response.get("timing", {}),
                "model_calls": saved["model_calls"],
                "response_path": str(path),
                "response_sha256": sha(path),
                "reviewer": "Codex direct source-image review"
                if chart
                else "DeepSeek automatic development assessment",
            }
        )
    assert len(rows) == len({r["id"] for r in rows}) == 283
    by_kind = {k: [r for r in rows if r["kind"] == k] for k in KINDS}

    def counts(selected):
        return dict(Counter(r["assessment"]["grade"] for r in selected))

    categories = {
        k: {
            "questions": len(v),
            "grades": counts(v),
            "strict_successes": sum(r["assessment"]["grade"] in {"complete", "correct_refusal"} for r in v),
            "median_seconds": median(r["seconds"] for r in v),
            "median_reported_stage_ms": {
                key: median(r["timing"][key] for r in v if key in r["timing"])
                for key in (
                    "resolution_ms",
                    "planning_ms",
                    "operator_ms",
                    "materialization_ms",
                    "chart_reading_ms",
                    "synthesis_ms",
                )
                if any(key in r["timing"] for r in v)
            },
            "median_db_ms": median(
                sum(step.get("observed_ms", 0) for step in r["steps"]) for r in v if r["steps"]
            )
            if any(r["steps"] for r in v)
            else None,
            "route_counts": dict(Counter(s["selected"] for r in v for s in r["steps"])),
            "selected_prediction": prediction_summary([s for r in v for s in r["steps"]]),
        }
        for k, v in by_kind.items()
    }
    steps = [s for r in rows for s in r["steps"]]
    route_counts = Counter(s["selected"] for s in steps)
    auxiliary_counts = sum((Counter(r["auxiliary_route_counts"]) for r in rows), Counter())

    def call_cost(calls):
        return {
            "reported_cost_usd": sum(c.get("usage", {}).get("cost") or 0 for c in calls),
            "calls": len(calls),
            "missing_cost_calls": sum(c.get("usage", {}).get("cost") is None for c in calls),
        }

    answer_calls = [c for r in rows for c in r["model_calls"]]
    historical = read("docs/results/estimator-refresh-v1.json")
    historical_checks = read("artifacts/revamp/estimator-refresh-v1/qa_all-checks.json")["after"]
    heldout = read("artifacts/revamp/estimator-refresh-v1/qa_heldout-checks.json")["after"]
    old_cases = {c["id"]: c for c in read("artifacts/revamp/estimator-refresh-v1/workload.json")["cases"]}
    kind_by_id = {q["id"]: q["kind"] for q in questions}
    post_idle = []
    for c in read("artifacts/revamp/estimator-refresh-v1/state-v1/test.json"):
        p = next(p for p in c["routes"] if p["id"] == c["selected"])
        f = next(p for p in c["routes"] if p["id"] == c["fastest"])
        post_idle.append(
            c
            | {
                "question_id": old_cases[c["id"]]["question_id"],
                "predicted_ms": p["predicted_ms"],
                "observed_ms": p["observed_ms"],
                "fastest_ms": f["observed_ms"],
                "absolute_error_ms": abs(p["predicted_ms"] - p["observed_ms"]),
                "planning_ms": p["planning_ms"],
                "all_routes": c["routes"],
            }
        )
    historical_by_kind = {
        k: {
            label: summary([c for c in cases if kind_by_id[c["question_id"]] == k])
            for label, cases in [
                ("warm_all", historical_checks),
                ("warm_heldout", heldout),
                ("post_idle_heldout", post_idle),
            ]
        }
        for k in KINDS
        if k != "visual_chart"
    }
    audit_paths = sorted((ROOT / "route-audit").glob("*.json"))
    audit = [read(p) for p in audit_paths]
    expected_audit = {(c["id"], c["kind"]) for c in read(ROOT / "audit-workload.json")["cases"]}
    if {(c["id"], c["kind"]) for c in audit} != expected_audit:
        raise ValueError("Isolated audit is incomplete or contains unexpected cases")
    audits_ok = [c for c in audit if c["status"] == "ok"]

    def audit_stats(cs):
        return {
            "operations": len(cs),
            "exact_fastest": sum(c["selected"] == c["fastest"] for c in cs),
            "within_20_percent": sum(c["regret"] <= 1.2 for c in cs),
            "median_factor": median(c["q_error"] for c in cs) if cs else None,
            "within_2x": sum(c["q_error"] <= 2 for c in cs),
            "signature_agreement": sum(c["signature_agreement"] for c in cs),
        }

    data = {
        "protocol": "overall-results-v1",
        "questions": len(rows),
        "grades": counts(rows),
        "strict_successes": sum(r["assessment"]["grade"] in {"complete", "correct_refusal"} for r in rows),
        "categories": categories,
        "failure_stages": dict(
            Counter(
                r["assessment"].get("failure_stage", "unclear")
                for r in rows
                if r["assessment"]["grade"] not in {"complete", "correct_refusal"}
            )
        ),
        "instrumentation_repair": read(ROOT / "instrumentation-repair.json"),
        "route_counts": dict(route_counts),
        "auxiliary_route_counts": dict(auxiliary_counts),
        "all_dispatch_counts": dict(route_counts + auxiliary_counts),
        "total_dispatches": sum((route_counts + auxiliary_counts).values()),
        "physical_steps": len(steps),
        "questions_without_answer_steps": sum(not r["steps"] for r in rows),
        "selected_prediction": prediction_summary(steps),
        "answering_cost": call_cost(answer_calls),
        "grading_cost": call_cost(judge_calls),
        "historical_estimator_by_category": historical_by_kind,
        "historical_estimator": historical["results"],
        "post_idle_heldout": read("docs/results/estimator-state-v1.json")["after"],
        "fresh_audit": audit_stats(audits_ok),
        "fresh_audit_cases": audits_ok,
        "fresh_audit_by_category": {k: audit_stats([c for c in audits_ok if c["kind"] == k]) for k in KINDS},
        "audit_errors": [c for c in audit if c["status"] != "ok"],
        "routes": ROUTES,
        "rows": rows,
        "sources": {
            "qa_manifest": str(ROOT / "manifest.json"),
            "qa_manifest_sha256": sha(ROOT / "manifest.json"),
            "chart_results": "docs/results/curated-chart-v1.json",
        },
    }
    Path("docs/results/overall-results-v1.json").write_text(json.dumps(data, indent=2) + "\n")
    lines = [
        "# Overall project results",
        "",
        "Updated October 19, 2026.",
        "",
        "## Scope and how to read these numbers",
        "",
        "**283 questions:** 90 methods, 76 figure-caption/context, 60 numerical, 5 multi-source, 26 mixed pilot controls, and the final 26 chart questions. All use the real-paper corpus; mock-data tests are separate.",
        "",
        "The 257 non-chart questions were answered afresh with the current unchanged engine and DeepSeek on inference.net. The 26 final chart answers are reused from their matching-code, direct Codex image review. Non-chart grades are automatic development judgments; chart grades are Codex review, not human gold. No answer-quality retries or question replacement after this run. References never enter answering.",
        "",
        "A reporting-only tracker bug initially interrupted nested numerical compiler calls. Only those tracker-error attempts were archived and rerun; successful completed answers were reused unchanged. No production code was changed. See `instrumentation-repair.json` for the affected IDs. Costs from interrupted/uncaptured attempts are outside the final-answer subtotal.",
        "",
        "Non-chart inference used three independent read-only workers. Its latency is concurrent-batch evidence, not an isolated single-user benchmark. Charts were measured serially in the preceding run. This is a development collection: the charts were deliberately curated using earlier outcomes, and pilot controls are reused development questions.",
        "",
        "## Answer accuracy",
        "",
        "Strict success means a complete answer or a justified refusal on an explicitly unanswerable reference. Partial answers do not count as strict success. Wrong answers, missing answers, disputed references and unassessed cases remain separate.",
        "",
    ]
    accuracy_rows = []
    for k, label in KINDS.items():
        c = categories[k]
        g = c["grades"]
        accuracy_rows.append(
            [
                label,
                c["questions"],
                g.get("complete", 0),
                g.get("correct_refusal", 0),
                g.get("partial", 0),
                g.get("wrong", 0),
                g.get("unanswered", 0),
                g.get("reference_problem", 0) + g.get("unassessed", 0),
                pct(c["strict_successes"], c["questions"]),
            ]
        )
    g = data["grades"]
    accuracy_rows.append(
        [
            "**Overall**",
            283,
            g.get("complete", 0),
            g.get("correct_refusal", 0),
            g.get("partial", 0),
            g.get("wrong", 0),
            g.get("unanswered", 0),
            g.get("reference_problem", 0) + g.get("unassessed", 0),
            pct(data["strict_successes"], 283),
        ]
    )
    lines += table(
        [
            "Category",
            "Questions",
            "Complete",
            "Correct refusal",
            "Partial",
            "Wrong",
            "Unanswered",
            "Disputed/unassessed",
            "Strict success",
        ],
        accuracy_rows,
    )
    lines += [
        "Figure-caption questions ask about source explanations or diagram captions; they are not the same as interpreting a graph. Chart questions require actual visual evidence. Pilot controls cover mixed intents and are not a sixth scientific topic.",
        "",
        "## Available physical routes and actual selections",
        "",
        f"{len(steps)} returned answer-plan selections across 283 questions; {data['questions_without_answer_steps']} questions had no returned answer execution steps (some still performed source-discovery DB work). One question can execute several operations and use several routes, so route counts do not sum to 283.",
        "",
    ]
    lines += table(
        [
            "Route",
            "What it does",
            "Answer steps",
            "Catalog/compiler invocations",
            "All DB dispatches",
            "Questions with answer route",
        ],
        [
            [
                p,
                description,
                route_counts[p],
                auxiliary_counts[p],
                route_counts[p] + auxiliary_counts[p],
                sum(any(s["selected"] == p for s in r["steps"]) for r in rows),
            ]
            for p, description in ROUTES.items()
        ],
    )
    lines += [
        f"Across the whole pipeline, **{data['total_dispatches']} DB dispatches** were captured/recovered: {len(steps)} answer steps plus {sum(auxiliary_counts.values())} auxiliary invocations. Non-chart auxiliary counts come from intercepted dispatches, including attempts before a later compiler failure; chart auxiliary counts come from uncached successful semantic catalog-retrieval logs. Auxiliary lookup execution is charged to resolution and is not included in the selected-answer-step prediction table below.",
        "",
        f"P05 accounts for {100 * route_counts['P05'] / len(steps):.1f}% of returned answer steps and {100 * (route_counts['P05'] + auxiliary_counts['P05']) / data['total_dispatches']:.1f}% of all captured/recovered DB dispatches. P06 is used mostly for catalog discovery, rather than final answer retrieval. Four active candidate routes were never chosen here; this workload does not demonstrate balanced use of all nine routes.",
        "",
    ]
    lines += [
        "N_ORDER is eligible only when the requested source columns have the covering numeric index and the operation permits it; it supports more than just maxima. Exact arithmetic remains database code. Hybrid routes combine semantic retrieval and source-linked measurements. Legacy P01–P12/ANN/reuse experiments are not additional interchangeable choices in this active engine.",
        "",
    ]
    lines += table(
        ["Question category", *ROUTES],
        [[KINDS[k], *[categories[k]["route_counts"].get(p, 0) for p in ROUTES]] for k in KINDS],
    )
    lines += ["Auxiliary catalog/compiler invocations by question category:", ""]
    lines += table(
        ["Category", "P05", "P06"],
        [
            [
                KINDS[k],
                sum(r["auxiliary_route_counts"].get("P05", 0) for r in by_kind[k]),
                sum(r["auxiliary_route_counts"].get("P06", 0) for r in by_kind[k]),
            ]
            for k in KINDS
        ],
    )
    for p in ROUTES:
        examples = [r for r in rows if any(s["selected"] == p for s in r["steps"])][:3]
        descriptions = "; ".join(r["id"] + ": " + r["question"] for r in examples)
        lines.append(
            f"**{p} examples:** "
            + (descriptions or "No selections in this QA run; see the separate physical demonstration below.")
            + "\n"
        )
    demonstration = read("docs/results/planner-demonstration-v1.json")
    lines += [
        "P05 is expected to dominate paper-scoped prose and chart questions: narrowing metadata first leaves a small FAISS subset. It is not forced, and route variety is not an accuracy metric. Many queries need the same efficient physical operation even though their scientific content differs.",
        "",
        f"The separate curated physical demonstration has route counts **{demonstration['routes']}**. Those are source-shaped operator probes selected to exhibit competitive routes, not another natural-language QA accuracy set. Full-scan candidates can work correctly yet never be cheapest on this indexed workload.",
        "",
        "## Estimator: what it predicts",
        "",
        "The deployed estimator is Extra Trees on log database latency plus route-specific post-idle calibration. Inputs describe the operation, rows/vectors inspected, selected sources, filters, joins and materialization work. It predicts each eligible route in milliseconds and selects the cheapest prediction. It does **not** predict the whole user-facing time, LLM/network calls, compilation or answer synthesis.",
        "",
        f"The saved fit used {historical['splits']['train']} training operations, {historical['splits']['tune']} tuning operations and {historical['splits']['test']} held-out operations, with multiple eligible route timings per operation. Paper-level splits keep the same paper out of both training and test. Separate post-idle factors used 27 training observations. Answer correctness is not a training target.",
        "",
        "Prediction factor = max(predicted/observed, observed/predicted); 1 is perfect, 2 is a factor-of-two error. Fastest-route accuracy asks whether the chosen route actually ran fastest among equivalent alternatives. Within 20% means its execution took no more than 1.2 times the fastest alternative. These are different metrics.",
        "",
        "### Fresh selected-route predictions during QA",
        "",
        "All returned answer steps with positive measured/predicted timings are covered here. Auxiliary catalog/compiler invocations are excluded because their raw execution timing was not separately captured. Non-chart timings include concurrent-worker CPU/cache effects. They cannot establish whether unexecuted alternatives were faster.",
        "",
    ]

    def factor(x):
        return f"{x:.2f}x" if x is not None else "—"

    lines += table(
        ["Category", "Timed steps", "Median prediction factor", "P95 factor", "Within 2x"],
        [
            [
                KINDS[k],
                s["operations"],
                factor(s["median_factor"]),
                factor(s["p95_factor"]),
                pct(s["within_2x"], s["operations"]),
            ]
            for k in KINDS
            if (s := categories[k]["selected_prediction"])
        ],
    )
    s = data["selected_prediction"]
    lines.append(
        f"Overall selected steps: {s['operations']}; median {factor(s['median_factor'])}; P95 {factor(s['p95_factor'])}; within 2x {pct(s['within_2x'], s['operations'])}.\n"
    )
    lines += [
        "### Fresh isolated route audit",
        "",
        "After inference stopped, up to four executable questions per category were selected by operator shape and stable hash, without using grades/timing outcomes. The sample uses captured DB operations, including catalog-source nomination as well as answer execution. Every eligible route was measured twice, reversing order, with one second idle before each measurement. No network calls, retraining or route forcing. This is a small current development audit, not a full-workload or untouched held-out guarantee.",
        "",
    ]
    lines += table(
        ["Category", "Audited steps", "Exactly fastest", "Within 20%", "Median factor", "Within 2x"],
        [
            [
                KINDS[k],
                s["operations"],
                pct(s["exact_fastest"], s["operations"]),
                pct(s["within_20_percent"], s["operations"]),
                factor(s["median_factor"]),
                pct(s["within_2x"], s["operations"]),
            ]
            for k in KINDS
            if (s := data["fresh_audit_by_category"][k])
        ],
    )
    s = data["fresh_audit"]
    lines.append(
        f"Overall fresh audit: {pct(s['exact_fastest'], s['operations'])} exactly fastest; {pct(s['within_20_percent'], s['operations'])} within 20%; median factor {factor(s['median_factor'])}. Equivalent outputs agreed on {s['signature_agreement']}/{s['operations']} cases. Audit errors: {len(data['audit_errors'])}.\n"
    )
    lines += ["The four choices that were not exactly fastest:", ""]
    lines += table(
        ["Question ID", "Chosen", "Fastest", "Chosen DB ms", "Fastest DB ms", "Time ratio"],
        [
            [
                c["id"],
                c["selected"],
                c["fastest"],
                f"{c['observed_ms']:.3f}",
                f"{c['fastest_ms']:.3f}",
                f"{c['regret']:.2f}x",
            ]
            for c in audits_ok
            if c["selected"] != c["fastest"]
        ],
    )
    lines += [
        "All recorded selections also matched the estimator's fresh audit-time choice. These misses concern local milliseconds, not whole-answer latency; the audit is too small to establish full-dataset fastest-route accuracy.",
        "",
    ]
    lines += [
        "### Larger saved estimator studies",
        "",
        "The physical runtime/features/model bindings still match. These are preserved measurements, not newly rerun QA. Warm full-workload results include training/tuning cases; the post-idle held-out study better represents returning from model calls. Do not quote warm full-workload numbers as held-out production accuracy.",
        "",
    ]
    lines += table(
        [
            "Category",
            "Warm full steps",
            "Warm exact fastest",
            "Warm median factor",
            "Held-out post-idle steps",
            "Post-idle exact fastest",
            "Post-idle median factor",
        ],
        [
            [
                KINDS[k],
                w.get("operations", 0),
                pct(w.get("exact_fastest", 0), w.get("operations", 0)),
                factor(w.get("median_q_error")),
                h.get("operations", 0),
                pct(h.get("exact_fastest", 0), h.get("operations", 0)),
                factor(h.get("median_q_error")),
            ]
            for k, d in historical_by_kind.items()
            if (w := d["warm_all"]) and (h := d["post_idle_heldout"])
        ],
    )
    for label, s in [
        ("Warm full workload (includes train/tune)", historical["results"]["qa_all"]["after"]),
        ("Warm held-out QA", historical["results"]["qa_heldout"]["after"]),
    ]:
        lines.append(
            f"- {label}: {s['operations']} operations; fastest {pct(s['exact_fastest'], s['operations'])}; within 20% {pct(s['within_20_percent'], s['operations'])}; median factor {s['median_q_error']:.2f}x."
        )
    s = data["post_idle_heldout"]
    lines += [
        f"- Held-out post-idle: {s['queries']} operations; fastest {pct(s['exact_fastest'], s['queries'])}; within 20% {pct(s['within_20_percent'], s['queries'])}; median factor {s['median_q_error']:.2f}x; within 2x {pct(s['within_factor_2'], s['queries'])}.",
        "",
        "The held-out post-idle study has little multi-source coverage and no dedicated final-chart stratum. Its unchosen global-FAISS predictions are weaker than its chosen-route predictions. Planning overhead can exceed execution time on tiny requests; accurate costs alone do not guarantee an end-to-end speedup.",
        "",
        "## Latency, cost and text-only RAG",
        "",
    ]
    lines += table(
        [
            "Category",
            "Median answer seconds",
            "Median resolution ms",
            "Median DB execution ms",
            "Median synthesis ms",
            "Known answer-call cost USD",
        ],
        [
            [
                KINDS[k],
                f"{categories[k]['median_seconds']:.2f}",
                f"{categories[k]['median_reported_stage_ms'].get('resolution_ms', 0):.1f}",
                f"{categories[k]['median_db_ms']:.1f}" if categories[k]["median_db_ms"] is not None else "—",
                f"{categories[k]['median_reported_stage_ms'].get('synthesis_ms', 0):.1f}",
                f"{call_cost([c for r in by_kind[k] for c in r['model_calls']])['reported_cost_usd']:.4f}",
            ]
            for k in KINDS
        ],
    )
    lines += [
        f"Latest-answer model cost subtotal: **${data['answering_cost']['reported_cost_usd']:.4f}**, across {data['answering_cost']['calls']} calls; {data['answering_cost']['missing_cost_calls']} calls lack reported cost. Fresh automatic grading cost separately: ${data['grading_cost']['reported_cost_usd']:.4f}. Excludes embeddings, ingestion, QA creation, coding-agent work and interrupted/setup attempts. Chart cost was incurred in the reused chart run.",
        "",
    ]
    lines += [
        "Resolution includes catalog/source interpretation and any structured compilation. DB execution includes returned physical steps and evidence assembly. Synthesis can be deterministic for exact numerical results; chart reading is an additional model stage. Component medians use available timings and do not add up to median wall time. Provider/model inference, rather than local DB operations, usually dominates total time.",
        "",
    ]
    rag = read("docs/results/corpus-text-rag-v2.json")
    lines += [
        "The preserved text-only baseline searched the same paper corpus using lexical/vector passage fusion (20 spans, 28,000 characters) and one DeepSeek answer call. It had no structured cells, source-image interpretation, typed compiler or database arithmetic. This is not a full-PDF multimodal baseline.",
        "",
        "The following is the **historical paired study**, not a fresh baseline against the updated answers above. It used the earlier provider/rubric; comparison with refreshed scores is contextual, not a controlled before/after claim. There is no matched text-only run for the final 26 curated chart questions.",
        "",
    ]
    lines += table(
        ["Category", "Historical engine success", "Historical text-RAG success"],
        [
            [
                KINDS[k],
                pct(v["full"]["successes"], v["full"]["questions"]),
                pct(v["text"]["successes"], v["text"]["questions"]),
            ]
            for k, v in rag["categories"].items()
        ],
    )
    lines += [
        "Historical overall: engine 218/257 strict successes vs text-only RAG 173/257; median 7.47 vs 3.22 seconds; known answer-call cost $0.8216 vs $0.0570. These exclude offline work and judging; baseline has one missing cost entry. The engine costs more because it compiles, executes structured operations and checks answers.",
        "",
        "## Corpus, mock data and remaining limitations",
        "",
    ]
    corpus = read("docs/results/corpus-publication-v1.json")["counts"]
    mock = next(
        scale for scale in read("docs/results/units-and-mock-attributes-v2.json")["mock_scales"]
        if scale["seed"] == 5101 and scale["measurements"] == 50000
    )
    lines += [
        f"The real-paper generation has {corpus['papers']} papers, {corpus['records']:,} canonical records, {corpus['kinds']['passage']:,} passages and {corpus['vectors']:,} FAISS vectors. {corpus['kinds']['measurement']:,} measurement candidates exist, but only {corpus['indexed_numeric_entries']:,} indexed entries are executable; unresolved units/attribution remain blocked.",
        "",
        f"The schema-aligned 50K mock has {mock['measurements']:,} measurements, {mock['records']:,} linked records, {mock['memberships']:,} capability memberships and {mock['vectors']:,} real embeddings. It is for operator correctness/scaling, not scientific-answer accuracy. Smaller 1K/10K/25K scales also exist. Saved SQL/reference checks and scaling studies are separate from the 283 natural-language QA results.",
        "",
        "The automatic reviewer also flags a reference-population inconsistency for CORPUS-CROSS-3. Its original partial judgment is retained, rather than silently revising the answer key. Scores remain development assessments and need source review for independent accuracy claims.",
        "",
        "Remaining issues include wrong model/configuration/metric interpretation, compiler refusal/disagreement, incomplete source coverage, uncertain units, and chart legend/category mistakes. Citation checks do not guarantee semantic truth. Cross-paper execution supports bounded subqueries and conservative compatibility decisions, not arbitrary scientific equivalence or unrestricted agent loops.",
        "",
        "## Non-complete answers",
        "",
        "Complete means the requested content is correct and sufficiently covered. Partial means useful correct content is present but a requested element is missing or a localized error remains. Wrong means a materially incorrect answer. Unanswered includes rejected answers, compiler blocks and errors that produce no usable answer; it is not the same as a confident wrong answer.",
        "",
        f"Non-complete answer stages assigned by the assessment: {data['failure_stages']}. These are diagnostic labels from the reviewer, not independently verified causal attribution. The detailed explanations follow.",
        "",
    ]
    failures = [r for r in rows if r["assessment"]["grade"] not in {"complete", "correct_refusal"}]
    lines += table(
        ["ID", "Category", "Outcome", "Explanation"],
        [
            [
                r["id"],
                KINDS[r["kind"]],
                r["assessment"]["grade"],
                r["assessment"].get("explanation", r.get("message") or r["assessment"].get("error_type", "")),
            ]
            for r in failures
        ],
    )
    lines += [
        "## Full question-to-route ledger",
        "",
        "Each row is one question; x2 means the route executed twice, usually for selected evidence and explanatory passages. Empty execution is explicitly listed. This is the actual production selection, not a hypothetical route assignment.",
        "",
    ]
    lines += table(
        ["Question ID", "Category", "Question", "Answer routes / step counts", "Auxiliary routes", "Outcome"],
        [
            [
                r["id"],
                KINDS[r["kind"]],
                r["question"],
                ", ".join(f"{p} x{n}" for p, n in Counter(s["selected"] for s in r["steps"]).items())
                or "No answer steps",
                ", ".join(f"{p} x{n}" for p, n in r["auxiliary_route_counts"].items()) or "—",
                r["assessment"]["grade"],
            ]
            for r in rows
        ],
    )
    lines += [
        "## Reproducibility",
        "",
        "Fresh QA: `scripts/run_overall_qa.py`; isolated audit: `scripts/audit_overall_estimator.py`; report: `scripts/report_overall_results.py`. Raw responses, assessment hashes, captured operations/vectors and audit timings: `artifacts/revamp/overall-qa-v1/`. Machine-readable consolidation: `docs/results/overall-results-v1.json`. Historical studies and original chart failures are preserved. No estimator training or production changes were made for this report.",
        "",
    ]
    Path("docs/overall-results.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {
                k: data[k]
                for k in [
                    "questions",
                    "grades",
                    "strict_successes",
                    "route_counts",
                    "physical_steps",
                    "questions_without_answer_steps",
                    "fresh_audit",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
