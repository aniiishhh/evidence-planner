"""Study helpers: independent vector checks, quality diagnostics and route audits."""

from collections import Counter

import numpy as np

from .evaluation import latency_summary


def quality(hits, truth, records, scores, positions, *, tolerance=2e-5):
    """Keep stable-ID recall primary; do not hide duplicate/tie substitutions."""
    found, wanted = {h["id"] for h in hits}, {h["id"] for h in truth}
    denominator = len(wanted)
    content = {records[positions[oid]]["content"] for oid in wanted}
    returned_content = {records[positions[oid]]["content"] for oid in found}
    boundary = min((scores[positions[oid]] for oid in wanted), default=float("inf"))
    return {
        "strict_id_recall": len(found & wanted) / denominator if denominator else 1.0,
        "distinct_truth_contents": len(content),
        "returned_distinct_contents": len(returned_content),
        "truth_content_coverage": len(content & returned_content) / len(content) if content else 1.0,
        "boundary_score_recall": min(
            denominator,
            sum(scores[positions[oid]] >= boundary - tolerance for oid in found),
        )
        / denominator
        if denominator
        else 1.0,
    }


def check_numpy(hits, scores, eligible_positions, ids, k, *, tolerance=2e-5):
    """Independent score, eligible set, output size and kth-boundary validation."""
    allowed = set(eligible_positions)
    by_id = {ids[p]: p for p in allowed}
    errors = []
    if len(hits) != min(k, len(allowed)):
        errors.append("wrong_result_count")
    if len({h["id"] for h in hits}) != len(hits):
        errors.append("duplicate_result_ids")
    if any(h["id"] not in by_id for h in hits):
        return errors + ["ineligible_result"]
    if any(abs(h["score"] - float(scores[by_id[h["id"]]])) > tolerance for h in hits):
        errors.append("independent_score_disagreement")
    expected = sorted((float(scores[p]) for p in allowed), reverse=True)[:k]
    returned = sorted((float(scores[by_id[h["id"]]]) for h in hits), reverse=True)
    if len(expected) == len(returned) and any(abs(a - b) > tolerance for a, b in zip(expected, returned)):
        errors.append("independent_topk_boundary_disagreement")
    return errors


def selected_key(explain, nlist):
    plan = explain["selected"]
    if plan in ("P05", "P06"):
        return plan
    p = explain["selected_parameters"]
    if plan == "P08" and p["nprobe"] >= nlist:
        return "P08-all"
    return f"{plan}-{p['nprobe']}"


def candidate_key(candidate, nlist):
    return selected_key(
        {"selected": candidate["plan"], "selected_parameters": candidate.get("parameters", {})}, nlist
    )


def route_summary(cases):
    """Allowed candidates follow declared contracts, never hindsight recall labels."""
    chosen, fastest = Counter(), Counter()
    regrets, errors, planning = [], [], []
    common = set.intersection(*(set(c["allowed"]) for c in cases))
    fixed = {p: 0.0 for p in common}
    total, oracle, violations = 0.0, 0.0, 0
    for c in cases:
        timings = {p: c["alternatives_total_ms"][p] for p in c["allowed"]}
        best = min(timings, key=timings.get)
        chosen[c["selected"]] += 1
        fastest[best] += 1
        regrets.append(timings[c["selected"]] / max(timings[best], 1e-9))
        total += c["total_ms"]["median"]
        oracle += timings[best]
        planning.append(c["planning_ms"]["median"])
        if c["target"] is not None and c["selected_recall"] < c["target"]:
            violations += 1
        for p in common:
            fixed[p] += timings[p]
        for p, estimate in c["estimated_ms"].items():
            actual = c["alternatives_search_ms"][p]
            errors.append(abs(estimate - actual) / max(actual, 1e-9))
    best_fixed = min(fixed, key=fixed.get)
    return {
        "requests": len(cases),
        "chosen": dict(chosen),
        "fastest_permitted": dict(fastest),
        "chosen_largest_share": max(chosen.values()) / len(cases),
        "fastest_largest_share": max(fastest.values()) / len(cases),
        "execution_plus_hydration_regret": latency_summary(regrets),
        "within_10_percent": sum(r <= 1.1 for r in regrets),
        "candidate_absolute_relative_cost_error": latency_summary(errors),
        "planning_ms": latency_summary(planning),
        "planner_total_ms": total,
        "oracle_without_planning_ms": oracle,
        "universally_permitted_fixed_totals_ms": fixed,
        "best_fixed": best_fixed,
        "best_fixed_over_planner": fixed[best_fixed] / max(total, 1e-9),
        "selected_per_query_recall_below_calibration_mean_target": violations,
        "mean_selected_strict_id_recall": float(np.mean([c["selected_recall"] for c in cases])),
        "qualification": "Mean-recall eligibility is based on calibration, not a per-query guarantee. Hindsight timings never feed routing. Fixed and oracle times include result hydration; planner totals also include planning.",
    }
