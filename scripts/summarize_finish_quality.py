"""Summarize the frozen Part 6 responses and explicit content-review annotations."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path("artifacts/revamp/finish-part6-v1")
RATINGS = {"complete", "correct_refusal", "partial", "wrong", "unanswered", "error"}


def read(path):
    return json.loads(path.read_text())


def source_regions(response, variant):
    if variant == "text":
        sources = [s.get("source", {}) for s in response.get("sources", {}).values()]
    else:
        result = response.get("result") or {}
        sources = [s.get("source", {}) for s in [*result.get("evidence", []), *result.get("measurements", [])]]
        sources += [s.get("source", {}) for s in (response.get("answer") or {}).get("sources", {}).values()]
    return {s["region_id"].removeprefix("region:") for s in sources if s and s.get("region_id")}


def summarize():
    manifest = read(ROOT / "manifest.json")
    reviews = read(ROOT / "assessment.json")
    ids = [q["id"] for q in manifest["questions"]]
    labels = {(r["id"], r["variant"]): r for r in reviews["cases"]}
    expected = {(qid, v) for qid in ids for v in ("full", "text")}
    if set(labels) != expected or len(reviews["cases"]) != len(expected):
        raise ValueError("Each frozen question needs exactly one review per variant")
    refs = {q["id"]: q for q in read(Path("data/revamp/qa-v1/references.json"))["questions"]}
    refs.update({q["id"]: q for q in read(ROOT / "fresh-references.json")})
    records, diagnostics = {}, []
    for qid, variant in sorted(expected):
        response_path = ROOT / "responses" / f"{qid}-{variant}.json"
        record = read(response_path)
        if record["id"] != qid or record["variant"] != variant:
            raise ValueError("Response identity mismatch")
        review = labels[qid, variant]
        if hashlib.sha256(response_path.read_bytes()).hexdigest() != review["response_sha256"]:
            raise ValueError("Reviewed response changed")
        if record["question"] != next(q["question"] for q in manifest["questions"] if q["id"] == qid):
            raise ValueError("Response question differs from frozen prompt")
        if any(c["replayed"] or c["provider"] != "DeepInfra" or
               c["model"] != manifest["model"].removesuffix(":nitro") for c in record["model_calls"]):
            raise ValueError("Unexpected provider/model or replayed inference")
        if review["rating"] not in RATINGS:
            raise ValueError("Unknown content-review rating")
        records[qid, variant] = record
        regions = source_regions(record["response"], variant)
        positive = set(refs[qid].get("source_region_ids", refs[qid].get("regions", [])))
        diagnostics.append({"id": qid, "variant": variant, "rating": review["rating"],
            "positive_reference_region_hit": bool(regions & positive) if positive else None,
            "retrieved_regions": sorted(regions), "expected_positive_regions": sorted(positive),
            "qualification": "Final materialized-source hit only; not catalog recall, completeness, or answer correctness."})
    changes = [str(p) for p, digest in manifest["source_bindings"].items()
               if hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest]
    if changes:
        raise ValueError(f"Frozen assessment source bindings changed: {changes}")
    groups = {}
    for split, selected_ids in [("pilot", ids[:26]), ("fresh", ids[26:]), ("all", ids)]:
        groups[split] = {}
        for variant in ("full", "text"):
            rows = [records[qid, variant] for qid in selected_ids]
            ratings = Counter(labels[qid, variant]["rating"] for qid in selected_ids)
            calls = [call for row in rows for call in row["model_calls"]]
            times = [row["wall_ms"] for row in rows]
            routes = Counter(step["selected"] for row in rows for step in row["response"].get("steps", []))
            numerical = [qid for qid in selected_ids if qid.startswith("RDEV-") and
                         (int(qid[-3:]) <= 12 or qid in {"RDEV-019", "RDEV-020", "RDEV-021", "RDEV-025"})]
            good = ratings["complete"] + ratings["correct_refusal"]
            groups[split][variant] = {
                "questions": len(rows), "ratings": dict(ratings),
                "fully_correct_or_correct_refusal": good,
                "fully_correct_or_correct_refusal_percent": round(100*good/len(rows), 2),
                "median_wall_seconds": round(median(times)/1000, 3),
                "p95_wall_seconds": round(float(np.percentile(times, 95))/1000, 3),
                "total_wall_seconds": round(sum(times)/1000, 3),
                "model_calls": len(calls), "model_replay_calls": sum(c["replayed"] for c in calls),
                "reported_inference_cost_usd": sum(c.get("usage", {}).get("cost", 0) or 0 for c in calls),
                "main_operator_route_counts": dict(routes),
                "main_operator_steps": sum(routes.values()),
                "median_planning_ms": median(row["response"].get("timing", {}).get("planning_ms", 0) for row in rows),
                "median_operator_ms_successful_responses": median([
                    row["response"]["timing"]["operator_ms"] for row in rows
                    if "operator_ms" in row["response"].get("timing", {})]) if any(
                        "operator_ms" in row["response"].get("timing", {}) for row in rows) else None,
                "numerical_pilot_questions": len(numerical),
                "numerical_pilot_ratings": dict(Counter(labels[q, variant]["rating"] for q in numerical)),
            }
    result = {"date": "2026-10-18", "scope": "Finish checklist Part 6 only", "status": "assessed_once",
              "generation_id": read(Path(manifest["descriptor"]))["generation_id"],
              "model": manifest["model"], "provider": manifest["provider"], "groups": groups,
              "review_policy": reviews["policy"], "findings": reviews["findings"],
              "stage_assessment": {
                  "extraction": {"new_ingestion_run": False,
                      "prior_development_table_sample": "26/26 targets; not corpus-wide extraction accuracy.",
                      "prior_development_figure_sample": "37/41 targets; four unextracted approximate curve endpoints.",
                      "prior_artifacts": ["data/revamp/reliable-tables-v2/source-sample-results.json",
                                          "data/revamp/figure-ingestion-v1/source-sample-results.json"],
                      "remaining": "Units, capability ownership and small-bar categories remain incomplete."},
                  "retrieval": {"diagnostic": "Per-response materialized-source intersections retained below.",
                      "limit": "Not exhaustive catalog recall. Pre-execution compiler failures do not establish retrieval failure. Text-only misses often reflect missing table cells in prose, not poor embeddings."},
                  "compilation": {"pilot_disagreement_blocks": ["RDEV-008", "RDEV-009", "RDEV-020", "RDEV-021"],
                      "silent_population_error": "RDEV-004", "fresh_decomposition_blocks": ["FRESH-02", "FRESH-04"]},
                  "execution": {"alternative_replay_in_this_run": False,
                      "result": "Inspected returned arithmetic matches frozen reference operands; wrong row scope is a compilation failure, not a cost-based physical-route error.",
                      "previous_route_study": "docs/results/finish-part5-v1.json"},
                  "refusals": {"expected_ids": reviews["policy"]["refusal_cases"],
                      "full": dict(Counter(labels[q, "full"]["rating"] for q in reviews["policy"]["refusal_cases"])),
                      "text": dict(Counter(labels[q, "text"]["rating"] for q in reviews["policy"]["refusal_cases"]))},
                  "answer_quality": "See strict complete/correct-refusal counts and separate partial/wrong/unanswered counts above.",
              },
              "qualifications": manifest["protocol_notes"] + [
                  "Content reviewed by the coding agent using frozen development references and saved source packets; no independent human evaluation.",
                  "Complete plus correct refusal is the strict success numerator. Partial answers are reported separately, not counted as full successes.",
                  "No physical alternatives timed in this QA run. Exact-fastest accuracy remains the separate Part 5 operator study.",
                  "Main route counts exclude catalog/context-resolution internals and failed pre-execution compilations.",
                  "Production code/data stayed unchanged during assessment. No score-driven reruns or tuning.",
              ], "cases": reviews["cases"], "retrieval_diagnostics": diagnostics,
              "artifacts": str(ROOT), "source_bindings_unchanged": True}
    target = Path("docs/results/finish-part6-v1.json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    summarize()
