"""Render the frozen final-demo evaluation and offline route replay as Markdown."""

from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "docs/results/final-demo-v1.json"
EVALUATION_RUN = ROOT / "artifacts/revamp/final-demo-v1/evaluation-v1"
ROUTE_REPLAY = ROOT / "artifacts/revamp/final-demo-v1/route-replay-v1/report.json"
ROUTE_OPERATIONS = ROOT / "artifacts/revamp/final-demo-v1/route-replay-v1/operations.json"
OUTPUT = ROOT / "docs/results/final-demo-v1.md"
GRADES = ("complete", "partial", "wrong", "unanswered")
VARIANTS = ("engine", "text")
CATEGORIES = ("numerical", "chart", "semantic")


def read(path):
    return json.loads(Path(path).read_text())


def json_id(value):
    """Match source_adapter.digest for response filenames without importing runtime code."""
    value = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(value).hexdigest()[:20]


def json_digest(value):
    """Match source_adapter.digest for manifest-bound JSON objects."""
    value = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(value).hexdigest()


def grade_counts(summary):
    counts = summary.get("grades", {})
    other = sum(value for grade, value in counts.items() if grade not in GRADES)
    return [counts.get(grade, 0) for grade in GRADES] + [other]


def count_text(summary):
    values = grade_counts(summary)
    return "/".join(str(value) for value in values)


def row_grade_text(rows, variant):
    counts = Counter(row.get(variant, {}).get("grade", "unanswered") for row in rows)
    values = [counts.get(grade, 0) for grade in GRADES]
    values.append(sum(count for grade, count in counts.items() if grade not in GRADES))
    return "/".join(str(value) for value in values)


def format_money(value):
    if value is None:
        return "unavailable"
    return f"${Decimal(str(value)):.4f}"


def cost_coverage(result):
    """Count price-bearing API calls from manifest-bound per-question records."""
    rows = result.get("rows", [])
    manifest_sha256 = result.get("manifest_sha256")
    coverage = {}
    for variant in VARIANTS:
        slices = {"overall": rows}
        slices.update({category: [row for row in rows if row.get("category") == category]
                       for category in CATEGORIES})
        stats = {name: {"records": 0, "expected_records": len(selected), "calls": 0,
                        "priced_calls": 0, "known_cost": Decimal("0")}
                 for name, selected in slices.items()}
        for question in rows:
            path = EVALUATION_RUN / variant / (json_id(question["id"]) + ".json")
            if not path.exists():
                continue
            saved = read(path)
            if (saved.get("manifest_sha256") != manifest_sha256
                    or saved.get("variant") != variant
                    or saved.get("id") != question["id"]
                    or saved.get("question") != question.get("question")):
                raise ValueError(f"Saved {variant} call log does not match the result manifest/question: {path}")
            call_log = saved.get("model_calls", [])
            for name, selected in slices.items():
                if name != "overall" and question not in selected:
                    continue
                stats[name]["records"] += 1
                stats[name]["calls"] += len(call_log)
                for call in call_log:
                    cost = call.get("usage", {}).get("cost")
                    if cost is not None:
                        stats[name]["priced_calls"] += 1
                        stats[name]["known_cost"] += Decimal(str(cost))
        coverage[variant] = stats
    return coverage


def cost_coverage_text(value):
    if value["records"] == 0:
        return "unavailable (call logs absent)"
    if value["calls"] == 0:
        return f"0 calls; logs {value['records']}/{value['expected_records']}"
    percent = 100 * value["priced_calls"] / value["calls"]
    suffix = "" if value["records"] == value["expected_records"] else (
        f"; logs {value['records']}/{value['expected_records']}"
    )
    return f"{value['priced_calls']}/{value['calls']} calls ({percent:.0f}%){suffix}"


def validate_reported_costs(result, coverage):
    for variant in VARIANTS:
        for slice_name, stats in coverage[variant].items():
            if stats["records"] != stats["expected_records"]:
                continue
            summary = (result.get("overall", {}).get(variant, {}) if slice_name == "overall"
                       else result.get("categories", {}).get(slice_name, {}).get(variant, {}))
            reported = summary.get("known_answer_cost_usd")
            if reported is None:
                continue
            if abs(stats["known_cost"] - Decimal(str(reported))) > Decimal("0.000001"):
                raise ValueError(f"Saved call logs disagree with reported {variant}/{slice_name} answer cost")


def route_cases(payload):
    if isinstance(payload, list):
        return payload
    for key in ("operations", "cases", "per_operation"):
        value = payload.get(key) if isinstance(payload, dict) else None
        if isinstance(value, list):
            return value
    return []


def case_route_measurements(case):
    outcomes = case.get("outcomes")
    if isinstance(outcomes, dict):
        return {
            route: value for route, value in outcomes.items()
            if isinstance(value, dict) and value.get("status", "ok") == "ok"
        }
    measurements = case.get("measurements")
    if isinstance(measurements, list):
        result = {}
        for item in measurements:
            route = item.get("route", item.get("plan", item.get("id")))
            if route and item.get("status", "ok") == "ok":
                result[route] = item
        return result
    return {}


def estimator_metrics(payload, operations=None):
    if isinstance(payload, dict) and isinstance(payload.get("overall"), dict):
        return {
            "overall": payload["overall"],
            "categories": payload.get("categories", {}),
            "protocol": payload.get("protocol"),
            "qualification": payload.get("qualification", []),
        }
    cases = route_cases(operations or payload)
    regrets, exact, within, evaluated = [], 0, 0, 0
    equivalent = 0
    for case in cases:
        measurements = case_route_measurements(case)
        observed = {route: value.get("observed_ms") for route, value in measurements.items()
                    if value.get("observed_ms") is not None}
        estimates = {route: value.get("estimated_ms") for route, value in measurements.items()
                     if value.get("estimated_ms") is not None}
        predicted = case.get("estimated_choice", case.get("selected"))
        if predicted not in estimates and estimates:
            predicted = min(estimates, key=lambda route: (estimates[route], route))
        if len(observed) < 2 or predicted not in observed:
            continue
        fastest = min(observed, key=lambda route: (observed[route], route))
        regret = observed[predicted] / observed[fastest]
        evaluated += 1
        regrets.append(regret)
        exact += predicted == fastest
        within += regret <= 1.2
        equivalent += bool(case.get("equivalent_outputs", case.get("output_agrees", False)))
    if not evaluated:
        return None
    regrets.sort()
    middle = len(regrets) // 2
    median_regret = (regrets[middle] if len(regrets) % 2
                     else (regrets[middle - 1] + regrets[middle]) / 2)
    return {"evaluated": evaluated, "cases": len(cases), "exact": exact,
            "within_20_percent": within, "median_regret": median_regret,
            "equivalent_outputs": equivalent}


def route_count_text(counts):
    if not counts:
        return "none"
    return ", ".join(f"{route} {count}" for route, count in sorted(counts.items()))


def render(result, replay=None, operations=None):
    rows = result.get("rows", [])
    costs = cost_coverage(result)
    validate_reported_costs(result, costs)
    lines = [
        "# Final demo results",
        "",
        f"Evaluation manifest: `{result.get('manifest_sha256', 'unavailable')}`.",
        "",
        "## Answers, latency, and known cost",
        "",
        "Grade columns are complete / partial / wrong / unanswered / other.",
        "Cost is the sum of provider-reported tracked answer-chat costs; coverage counts tracked chat calls with a reported cost.",
        "Latency is end-to-end per-question time under concurrent inference and is descriptive.",
        "",
        "| Slice | System | Questions | Grades C/P/W/U/other | Median seconds | Known answer cost | Cost coverage |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for slice_name, summaries in [("Overall", result.get("overall", {})),
                                  *[(name.title(), result.get("categories", {}).get(name, {}))
                                    for name in CATEGORIES]]:
        for variant in VARIANTS:
            summary = summaries.get(variant, {})
            if not summary:
                continue
            variant_name = "Grounded engine" if variant == "engine" else "Text RAG"
            median_seconds = summary.get("median_seconds")
            median_text = "—" if median_seconds is None else f"{median_seconds:.2f}"
            lines.append(
                f"| {slice_name} | {variant_name} | {summary.get('questions', 0)} | {count_text(summary)} | "
                f"{median_text} | {format_money(summary.get('known_answer_cost_usd'))} | "
                f"{cost_coverage_text(costs[variant][slice_name.casefold()])} |"
            )

    lines += ["", "## Chart questions: metadata and image modes", "",
              "Evidence mode is the frozen workload tag. Engine chart status is the observed runtime mode; Text RAG remains passage-only.",
              "",
              "| Mode | Questions | Engine C/P/W/U/other | Text RAG C/P/W/U/other | Engine chart status |",
              "| --- | ---: | ---: | ---: | --- |"]
    chart_rows = [row for row in rows if row.get("category") == "chart"]
    modes = sorted({row.get("evidence_mode", "unspecified") for row in chart_rows})
    if not modes:
        lines.append("| unavailable | 0 | — | — | — |")
    for mode in modes:
        subset = [row for row in chart_rows if row.get("evidence_mode", "unspecified") == mode]
        statuses = Counter(row.get("engine", {}).get("chart_mode", "unavailable") for row in subset)
        lines.append(
            f"| {mode} | {len(subset)} | {row_grade_text(subset, 'engine')} | "
            f"{row_grade_text(subset, 'text')} | {route_count_text(statuses)} |"
        )

    lines += ["", "## Selected answer routes by category", "",
              "Counts come from saved evaluator traces. Answer routes include selected steps even when execution failed or the response was a clarification, so they are attempted-route counts, not successful-answer counts. All routes also include physical retrieval/context operations.",
              "",
              "| Slice | System | Answer routes | All recorded routes |",
              "| --- | --- | --- | --- |"]
    for slice_name, summaries in [("Overall", result.get("overall", {})),
                                  *[(name.title(), result.get("categories", {}).get(name, {}))
                                    for name in CATEGORIES]]:
        for variant in VARIANTS:
            summary = summaries.get(variant, {})
            if summary:
                variant_name = "Grounded engine" if variant == "engine" else "Text RAG"
                lines.append(
                    f"| {slice_name} | {variant_name} | {route_count_text(summary.get('answer_routes', {}))} | "
                    f"{route_count_text(summary.get('all_routes', {}))} |"
                )

    lines += ["", "## Offline estimator replay", ""]
    if replay is None:
        lines += [f"Pending: `{ROUTE_REPLAY.relative_to(ROOT)}` has not been produced. No estimator accuracy or regret is reported.", ""]
    else:
        metrics = estimator_metrics(replay, operations)
        if replay.get("input_manifest_sha256") != result.get("manifest_sha256"):
            raise ValueError("Route replay belongs to a different frozen evaluation manifest")
        if (operations is not None and replay.get("operations_sha256")
                and json_digest(operations) != replay["operations_sha256"]):
            raise ValueError("Route operation details do not match the replay report digest")
        if metrics is None:
            lines += ["Replay data is present, but it does not contain enough measured route pairs to compute estimator metrics.", ""]
        elif "overall" in metrics:
            lines += [
                "| Slice | Answer operations | Fully equivalent | Exact fastest route | Within 20% | Median regret | Mean regret |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            slices = [("Overall", metrics["overall"])] + [
                (name.title(), metrics["categories"].get(name, {})) for name in CATEGORIES
            ]
            for slice_name, summary in slices:
                if not summary:
                    continue
                answer_ops = summary.get("answer_operations", 0)
                fully_equivalent = summary.get("fully_equivalent_operations", 0)
                exact = summary.get("selected_exact_fastest_count", 0)
                exact_rate = summary.get("selected_exact_fastest_rate")
                within = summary.get("within_20_percent_count", 0)
                within_rate = summary.get("within_20_percent_rate")
                exact_text = f"{exact}/{fully_equivalent}" if fully_equivalent else "—"
                within_text = f"{within}/{fully_equivalent}" if fully_equivalent else "—"
                if exact_rate is not None:
                    exact_text += f" ({exact_rate * 100:.0f}%)"
                if within_rate is not None:
                    within_text += f" ({within_rate * 100:.0f}%)"
                median_regret = summary.get("median_regret")
                mean_regret = summary.get("mean_regret")
                median_text = "—" if median_regret is None else f"{median_regret:.3f}×"
                mean_text = "—" if mean_regret is None else f"{mean_regret:.3f}×"
                lines.append(
                    f"| {slice_name} | {answer_ops} | {fully_equivalent}/{answer_ops} | "
                    f"{exact_text} | {within_text} | {median_text} | {mean_text} |"
                )
            lines += [
                "", "### Predicted milliseconds", "",
                "Route ranking and predicted time accuracy are separate measurements. The active model was reused after verifying unchanged physical operators. It was not retrained for this workload.", "",
                "| Slice | Route observations | Median absolute error | Mean absolute error | Median percentage error |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for slice_name, summary in slices:
                if summary:
                    lines.append(
                        f"| {slice_name} | {summary['route_estimate_observations']} | "
                        f"{summary['median_absolute_error_ms']:.2f} ms | "
                        f"{summary['mean_absolute_error_ms']:.2f} ms | "
                        f"{summary['median_absolute_percentage_error']:.1f}% |"
                    )
            lines += ["", "Absolute time predictions remain poorly calibrated on this resident-index replay, despite good route ranking. A high fastest-route rate does not establish accurate millisecond predictions."]
            lines += ["", "Offline physical route timings are separate from answer generation, query compilation, and network latency."]
            qualifications = metrics.get("qualification", [])
            if isinstance(qualifications, str):
                qualifications = [qualifications]
            if qualifications:
                lines.append("")
            for qualification in qualifications:
                lines.append(f"- {qualification}")
            lines.append("")
        else:
            lines += [
                f"- Probes with a measured predicted route and at least two eligible route timings: {metrics['evaluated']}/{metrics['cases']}.",
                f"- Exact fastest-route predictions: {metrics['exact']}/{metrics['evaluated']}.",
                f"- Predictions within 20% of the measured fastest route: {metrics['within_20_percent']}/{metrics['evaluated']}.",
                f"- Median measured regret (predicted-route time / fastest measured time): {metrics['median_regret']:.3f}×.",
                f"- Equivalent outputs across replayed routes: {metrics['equivalent_outputs']}/{metrics['evaluated']}.",
                "- Replay uses offline cached queries and local resident indexes; it makes no provider calls. Timings are one pass and are not end-to-end answer latency or controlled cold-start benchmarks.",
                "",
            ]

    lines += [
        "## Remaining gaps", "",
        "- Complete-answer accuracy is 82.5%, below the earlier 90% aspiration. Metadata source resolution, a few visual requests, and linked numeric evidence still fail or miss required details.",
        "- All six primary routes occur. P05 accounts for 53/97 selected traces (54.6%). P05_POST and P06_POST occur only 2 and 3 times, below the workload target of four uses each. Runtime routing has no quota.",
        "- The smaller frozen set includes harder linked requests and new metadata questions. Its score cannot be treated as a controlled improvement or regression against older question collections.", "",
        "## Limitations",
        "",
        "- This is a curated 80-question demonstration set, not a representative sample of all papers or questions.",
        "- Grades come from an automatic source-grounded judge and are not human gold labels.",
        "- Broad discovery may cite multiple papers, but the workload does not request cross-paper numerical pooling.",
        "- Known answer cost excludes query-embedding charges and tracked chat calls whose provider usage omitted a cost; see call coverage above. No unknown costs are estimated.",
        "- Route replay measures physical operators separately from synthesis, query compilation, and network latency.",
        "",
    ]
    return "\n".join(lines)


def main():
    if not EVALUATION.exists():
        content = "\n".join([
            "# Final demo results",
            "",
            f"Pending: `{EVALUATION.relative_to(ROOT)}` has not been produced. No evaluation values are reported.",
            f"Pending: `{ROUTE_REPLAY.relative_to(ROOT)}` has not been produced. No estimator metrics are reported.",
            "",
        ])
    else:
        result = read(EVALUATION)
        replay = read(ROUTE_REPLAY) if ROUTE_REPLAY.exists() else None
        operations = read(ROUTE_OPERATIONS) if ROUTE_OPERATIONS.exists() else None
        content = render(result, replay, operations)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(content)
    print(OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
