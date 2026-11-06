"""Render the frozen final-demo evaluation and offline route replay as Markdown."""

from collections import Counter
from decimal import Decimal
import hashlib
import argparse
import json
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "artifacts/revamp/final-demo-v1"
GRADES = ("complete", "partial", "wrong", "unanswered")
VARIANTS = ("engine", "text")
CATEGORIES = ("numerical", "chart", "semantic")


def evaluation_root(version="v1", output_dir=None):
    if output_dir is not None:
        return Path(output_dir)
    return ARTIFACT_ROOT / ("evaluation-v1" if version == "v1" else f"evaluation-{version}")


def replay_root(version="v1", output_dir=None):
    if output_dir is not None:
        return Path(output_dir)
    return ARTIFACT_ROOT / ("route-replay-v1" if version == "v1" else f"route-replay-{version}")


def path_label(path):
    try:
        return Path(path).relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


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


def cost_coverage(result, evaluation_run):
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
            path = evaluation_run / variant / (json_id(question["id"]) + ".json")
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


def render(result, replay=None, operations=None, *, evaluation_run, replay_path):
    rows = result.get("rows", [])
    costs = cost_coverage(result, evaluation_run)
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
        "| Slice | System | Questions | Grades C/P/W/U/other | Median seconds (timing source) | Known answer cost | Cost coverage |",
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
            median_text = "—" if median_seconds is None else (
                f"{median_seconds:.2f} ({summary.get('timing_origin', 'fresh')})")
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

    timing = result.get("timing_provenance", {})
    if "reused" in str(timing.get("text", "")).lower():
        lines += ["", "Text RAG answers and judgments were reused from the validated prior evaluation. Its displayed latency and cost are historical baseline measurements; engine latency and cost are fresh for this version.", ""]

    lines += ["", "## Numerical questions: direct and linked evidence", "",
              "Groups use only the frozen question subcategory: semantic_linked_measurement is linked; all other numerical subcategories are direct calculation.",
              "",
              "| Group | System | Questions | Grades C/P/W/U/other | Median seconds (timing source) |",
              "| --- | --- | ---: | ---: | ---: |"]
    numerical_groups = {
        "direct_calculation": [row for row in rows if row.get("category") == "numerical"
                               and row.get("subcategory") != "semantic_linked_measurement"],
        "semantic_linked_measurement": [row for row in rows if row.get("category") == "numerical"
                                         and row.get("subcategory") == "semantic_linked_measurement"],
    }
    for group, subset in numerical_groups.items():
        for variant in VARIANTS:
            summary = result.get("numerical_subcategories", {}).get(group, {}).get(variant, {})
            if not summary and subset:
                times = [item.get(variant, {}).get("wall_ms") for item in subset
                         if item.get(variant, {}).get("wall_ms") is not None]
                summary = {
                    "questions": len(subset),
                    "grades": dict(Counter(item.get(variant, {}).get("grade", "unanswered") for item in subset)),
                    "median_seconds": median(times) / 1000 if times else None,
                    "timing_origin": subset[0].get(variant, {}).get("timing_origin", "unknown"),
                }
            if not summary:
                continue
            variant_name = "Grounded engine" if variant == "engine" else "Text RAG"
            median_seconds = summary.get("median_seconds")
            median_text = "—" if median_seconds is None else (
                f"{median_seconds:.2f} ({summary.get('timing_origin', 'fresh')})")
            lines.append(f"| {group} | {variant_name} | {summary.get('questions', 0)} | "
                         f"{count_text(summary)} | {median_text} |")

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
        lines += [f"Pending: `{path_label(replay_path)}` has not been produced. No estimator accuracy or regret is reported.", ""]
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

    route_counts = (replay or {}).get("route_counts", {})
    if route_counts:
        lines += ["", "### Physical replay route distribution", "",
                  "Counts are captured selected answer operations, eligible primary routes and successful route measurements.",
                  "",
                  "| Slice | Route | Selected | Eligible | Measured |",
                  "| --- | --- | ---: | ---: | ---: |"]
        route_slices = [("Overall", route_counts.get("overall", {}))] + [
            (name.title(), route_counts.get("categories", {}).get(name, {})) for name in CATEGORIES
        ]
        for slice_name, counts in route_slices:
            selected = counts.get("selected", {})
            eligible = counts.get("eligible", {})
            measured = counts.get("measured", {})
            for route in sorted(set(selected) | set(eligible) | set(measured)):
                lines.append(f"| {slice_name} | {route} | {selected.get(route, 0)} | "
                             f"{eligible.get(route, 0)} | {measured.get(route, 0)} |")

    overall_engine = result.get("overall", {}).get("engine", {})
    engine_questions = overall_engine.get("questions", 0)
    engine_complete = overall_engine.get("grades", {}).get("complete", 0)
    complete_rate = 100 * engine_complete / engine_questions if engine_questions else 0
    lines += [
        "", "## Remaining gaps", "",
        f"- Grounded engine complete grades: {engine_complete}/{engine_questions} ({complete_rate:.1f}%).",
    ]
    linked = result.get("numerical_subcategories", {}).get("semantic_linked_measurement", {}).get("engine")
    if linked:
        linked_count = linked.get("questions", 0)
        linked_complete = linked.get("grades", {}).get("complete", 0)
        lines.append(f"- Linked measurement questions complete: {linked_complete}/{linked_count}.")
    if result.get("version") == "v2":
        lines += [
            "- Compared with the same frozen v1 questions, charts improved from 19/25 to 23/25 and semantic answers from 22/25 to 23/25. Numerical completeness stayed at 25/30.",
            "- Direct calculations remain 21/22 complete. Linked evidence is 4/8, with missed aggregate/source context, irrelevant linked examples and drafts rejected by numerical support checks.",
            "- Some individual linked questions regressed while others improved. The aggregate numerical score alone does not establish regression-free behavior.",
            "- All six routes occur, but P05 is 56/101 selected steps (55.4%) and P05_POST has only three uses, below the four-use target. No routing quota was added.",
        ]
    lines += [
        "- This curated 80-question demonstration does not represent all papers or user questions.",
        "- Scores are comparisons against the frozen reference set and should not be read as a controlled comparison with older question collections.", "",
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


def main(version="v1", output_dir=None, evaluation_dir=None, route_dir=None):
    results_dir = Path(output_dir) if output_dir is not None else ROOT / "docs/results"
    evaluation_path = results_dir / f"final-demo-{version}.json"
    evaluation_run = evaluation_root(version, evaluation_dir)
    replay_dir = replay_root(version, route_dir)
    route_replay = replay_dir / "report.json"
    route_operations = replay_dir / "operations.json"
    output_path = results_dir / f"final-demo-{version}.md"
    if not evaluation_path.exists():
        content = "\n".join([
            "# Final demo results",
            "",
            f"Pending: `{path_label(evaluation_path)}` has not been produced. No evaluation values are reported.",
            f"Pending: `{path_label(route_replay)}` has not been produced. No estimator metrics are reported.",
            "",
        ])
    else:
        result = read(evaluation_path)
        replay = read(route_replay) if route_replay.exists() else None
        operations = read(route_operations) if route_operations.exists() else None
        content = render(result, replay, operations, evaluation_run=evaluation_run, replay_path=route_replay)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content)
    print(path_label(output_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--output-dir", type=Path, help="Result directory containing the evaluation JSON; defaults to docs/results")
    parser.add_argument("--evaluation-dir", type=Path, help="Evaluation artifact directory; defaults to evaluation-<version>")
    parser.add_argument("--route-dir", type=Path, help="Route replay directory; defaults to route-replay-<version>")
    args = parser.parse_args()
    main(args.version, args.output_dir, args.evaluation_dir, args.route_dir)
