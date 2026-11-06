#!/usr/bin/env python3
"""Replay captured final-demo operations through equivalent physical routes.

This is an offline database measurement pass. It never recompiles natural
language, embeds a new question, writes an answer, or calls an inference API.
Every route measurement uses the typed operation and cached query vector saved
by ``evaluate_final_demo.py``. Scan references are deliberately excluded.
"""

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

import faiss
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from evidence_planner.revamp import native_costs
from evidence_planner.revamp.cost_regression import predict
from evidence_planner.revamp.grounded_query import Step
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.presentation import PRIMARY_ROUTES
from evidence_planner.revamp.source_adapter import digest, read, sha


EVALUATION = Path("artifacts/revamp/final-demo-v1/evaluation-v1")
REPLAY = Path("artifacts/revamp/final-demo-v1/route-replay-v1")
DESCRIPTOR = Path("data/revamp/corpus-v1/searchable.json")
WORKLOAD = Path("data/revamp/corpus-v1/qa/final-demo-v1.json")
PHYSICAL_CONTRACT = Path("artifacts/revamp/final-demo-v1/physical-contract.json")
COST_BINDING = Path("artifacts/revamp/final-demo-v1/cost-binding.json")
EVALUATOR = Path("scripts/evaluate_final_demo.py")
BINDER = Path("scripts/bind_final_demo_costs.py")
V1_EVALUATOR_SHA256 = "6deb945020ff21986b790ff0863ab7e6de607e90362d7f80f9173b29e8ba1d20"
ROUTE_ORDER_SALT = "final-demo-route-replay-v1"
NUMERICAL_CATEGORIES = {"numerical", "chart", "semantic"}


def repo_path(path):
    return REPO / path


def evaluation_root(version="v1", output_dir=None):
    if output_dir is not None:
        return Path(output_dir)
    return EVALUATION if version == "v1" else EVALUATION.parent / f"evaluation-{version}"


def replay_root(version="v1", output_dir=None):
    if output_dir is not None:
        return Path(output_dir)
    return REPLAY if version == "v1" else REPLAY.parent / f"route-replay-{version}"


def atomic_json(path, value):
    path = repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def close(a, b, *, relative=1e-8, absolute=1e-10):
    return math.isclose(float(a), float(b), rel_tol=relative, abs_tol=absolute)


def require_file(path, label):
    full = repo_path(path)
    if not full.is_file():
        raise ValueError(f"Missing {label}: {path}")
    return full


def validate_inputs(evaluation_dir=EVALUATION):
    manifest_path = require_file(evaluation_dir / "manifest.json", "frozen evaluation manifest")
    complete_path = require_file(evaluation_dir / "complete.json", "completed final evaluation marker")
    manifest = read(manifest_path)
    complete = read(complete_path)

    questions = manifest.get("questions", [])
    if len(questions) != 80 or len({q.get("id") for q in questions}) != 80:
        raise ValueError("Expected the completed 80-question final-demo evaluation")
    categories = Counter(q.get("category") for q in questions)
    if categories != Counter(numerical=30, chart=25, semantic=25):
        raise ValueError(f"Unexpected frozen workload category counts: {dict(categories)}")
    manifest_sha = sha(manifest_path)
    if complete.get("manifest_sha256") != manifest_sha or complete.get("questions") != 80:
        raise ValueError("The final evaluation completion marker is not bound to this manifest")

    expected_bindings = {
        "descriptor_sha256": DESCRIPTOR,
        "workload_sha256": WORKLOAD,
    }
    for field, path in expected_bindings.items():
        expected = manifest.get(field)
        if not expected or sha(require_file(path, field)) != expected:
            raise ValueError(f"The frozen evaluation {field} binding no longer matches {path}")
    evaluator_sha = manifest.get("script_sha256")
    expected_evaluator_sha = V1_EVALUATOR_SHA256 if manifest.get("version") is None else sha(EVALUATOR)
    if evaluator_sha != expected_evaluator_sha:
        raise ValueError("The frozen evaluation script binding no longer matches its version")
    for path, expected in manifest.get("code", {}).items():
        current = repo_path(path)
        if not current.is_file() or sha(current) != expected:
            raise ValueError(f"The final evaluation runtime changed after capture: {path}")
    if not manifest.get("code"):
        raise ValueError("The frozen evaluation manifest has no runtime code bindings")

    return {
        "manifest": manifest,
        "manifest_sha256": manifest_sha,
        "complete_sha256": sha(complete_path),
        "questions": questions,
    }


def validate_model(api, evaluation):
    if not api.cost_model:
        raise ValueError("No compatible measured cost model is bound to the active evidence generation")
    if api.cost_model.get("status") != "compatible_final_demo_v1":
        raise ValueError("The active cost model is not the physically verified final-demo binding")
    binding_path = require_file(COST_BINDING, "final-demo physical cost binding")
    binding = read(binding_path)
    bound_path = Path(binding.get("model_path", ""))
    if not bound_path.is_absolute():
        bound_path = REPO / bound_path
    if bound_path.resolve() != native_costs.path(api).resolve():
        raise ValueError("The physical cost binding points at a different model file")
    if binding.get("identity") != api.cost_model.get("identity"):
        raise ValueError("The loaded model does not match the recorded physical cost binding")
    if evaluation["manifest"].get("faiss_threads") != faiss.omp_get_max_threads():
        raise ValueError("FAISS thread count differs from the frozen final evaluation")

    provenance = api.cost_model.get("compatibility_provenance", {})
    contract_path = require_file(PHYSICAL_CONTRACT, "physical operator contract")
    if provenance.get("physical_contract_sha256") != sha(contract_path):
        raise ValueError("The measured cost model is not bound to the current physical contract")
    if provenance.get("prior_identity") != binding.get("prior_identity"):
        raise ValueError("The cost-model binding does not match its recorded prior estimator")
    if provenance.get("script_sha256") != sha(require_file(BINDER, "cost-model binder")):
        raise ValueError("The physical cost binding script changed after model binding")
    return {"binding": binding, "binding_sha256": sha(binding_path)}


def expected_queries(response):
    query = response.get("query") or {}
    if query.get("kind") == "numerical" and query.get("steps"):
        return [("Step", item) for item in query["steps"]]
    if query.get("retrieval_steps"):
        return [("RetrievalQuery", item) for item in query["retrieval_steps"]]
    if query.get("kind") in {"semantic", "hybrid"}:
        return [("RetrievalQuery", query)]
    return []


def trace_matches_query(trace, record):
    compiled = trace.get("compiled")
    if not compiled:
        return True
    query = record.get("query") or {}
    if record.get("type") == "Step":
        if compiled.get("kind") not in {None, "numerical"}:
            return False
        if compiled.get("operation") and compiled["operation"] != query.get("operation"):
            return False
        selected_inputs = [selection.get("column") for selection in query.get("selections", [])]
        compiled_inputs = [item.get("column") for item in compiled.get("inputs", []) if isinstance(item, dict)]
        if compiled_inputs and selected_inputs != compiled_inputs:
            return False
        if compiled.get("limit") is not None and compiled.get("limit") != query.get("limit"):
            return False
        if compiled.get("group_by") is not None and compiled.get("group_by") != query.get("group_by", []):
            return False
        return True
    if record.get("type") == "RetrievalQuery":
        if compiled.get("kind") and compiled["kind"] != query.get("kind"):
            return False
        if compiled.get("operation") not in {None, "retrieve"}:
            return False
        expected_labels = query.get("labels", []) or ["all evidence types"]
        if compiled.get("inputs") and compiled["inputs"] != expected_labels:
            return False
        if compiled.get("limit") is not None and compiled.get("limit") != query.get("limit"):
            return False
        return True
    return False


def trace_matches_capture(trace, record, expected=None):
    if record.get("selected") != trace.get("selected"):
        return False
    if expected is not None:
        expected_type, expected_query = expected
        if record.get("type") != expected_type or record.get("query") != expected_query:
            return False
    if not trace_matches_query(trace, record):
        return False
    observed = trace.get("observed_ms")
    captured_observed = record.get("observed_ms")
    if observed is not None and captured_observed is not None and not close(observed, captured_observed, relative=0, absolute=1e-8):
        return False
    return True


def match_answer_operations(response, captured):
    """Map answer-step traces to saved execute calls and classify leftovers conservatively."""
    traces = response.get("steps", [])
    expected = expected_queries(response)
    exact_positioned = len(expected) == len(traces)
    used = set()
    matched, failed_matches, issues = [], [], []
    last_index = -1

    for index, trace in enumerate(traces):
        typed = expected[index] if exact_positioned else None
        candidates = [i for i, record in enumerate(captured)
                      if i not in used and trace_matches_capture(trace, record, typed)]
        if not candidates and typed is not None:
            # Preserve the trace match where typed serialization differs, but only
            # when its compiler summary still identifies the same operation.
            candidates = [i for i, record in enumerate(captured)
                          if i not in used and trace_matches_capture(trace, record, None)
                          and record.get("type") == typed[0]]
        if not candidates:
            issues.append({"trace_step": trace.get("step", index + 1),
                           "selected": trace.get("selected"),
                           "reason": "No captured execute call matched route, operation, and observed time"})
            continue
        after_previous = [i for i in candidates if i > last_index]
        chosen = min(after_previous or candidates)
        used.add(chosen)
        last_index = chosen
        entry = {"trace": trace, "capture_index": chosen,
                 "match_method": "typed_query_and_trace" if typed and captured[chosen].get("query") == typed[1]
                 else "compiled_trace_and_timing",
                 "ambiguous_candidates": len(candidates)}
        if trace.get("execution_status") == "failed" or response.get("status") != "ok":
            failed_matches.append(entry)
        else:
            matched.append(entry)
    remaining = [i for i in range(len(captured)) if i not in used]
    if response.get("status") == "ok" and not issues:
        auxiliary, unclassified = remaining, []
    else:
        auxiliary, unclassified = [], remaining
    return matched, auxiliary, issues, failed_matches, unclassified


def restore_query(record, vector_archive):
    operation_type = record.get("type")
    raw = record.get("query")
    if not isinstance(raw, dict):
        raise ValueError("Captured operation is missing its typed query")
    if operation_type == "Step":
        query = Step.model_validate(raw)
    elif operation_type == "RetrievalQuery":
        query = RetrievalQuery.model_validate(raw)
    else:
        raise ValueError(f"Unknown captured operation type: {operation_type}")

    key = record.get("vector_key")
    if key is None:
        if operation_type == "RetrievalQuery":
            raise ValueError("A captured retrieval operation has no cached query vector key")
        return query, None
    if vector_archive is None or key not in vector_archive.files:
        raise ValueError(f"Cached query vector {key} is missing from the frozen evaluation output")
    vector = np.asarray(vector_archive[key], dtype="float32")
    if vector.ndim != 1 or digest(vector.tolist()) != key:
        raise ValueError(f"Cached query vector {key} failed its content hash")
    return query, vector


def validate_selected_features(captured, replayed):
    """Ensure captured and rebuilt work features describe the same physical query."""
    if not isinstance(captured, dict):
        raise ValueError("Captured selected route has no estimator features")
    for name in native_costs.FEATURES:
        if name == "operator_idle_seconds":
            continue
        if name not in captured or name not in replayed:
            raise ValueError(f"Captured route feature is missing: {name}")
        if not close(captured[name], replayed[name], relative=1e-10, absolute=1e-10):
            raise ValueError(f"Captured route feature changed for {name}")
    if not math.isfinite(float(captured.get("operator_idle_seconds", float("nan")))):
        raise ValueError("Captured route is missing its planning-time activity feature")


def estimate_at_captured_idle(api, plan_id, features, idle_seconds):
    """Apply the bound model at the captured planning activity snapshot."""
    vector = [features[name] for name in native_costs.FEATURES]
    base = predict(api.cost_model, vector)
    calibration = api.cost_model.get("idle_calibration")
    if calibration:
        denominator = calibration["idle_seconds"] - calibration["active_seconds"]
        if denominator <= 0:
            raise ValueError("Bound cost model has an invalid idle calibration interval")
        fraction = min(1.0, max(0.0,
            (idle_seconds - calibration["active_seconds"]) / denominator))
        base *= 1 + fraction * (calibration["route_factors"].get(plan_id, 1) - 1)
    value = float(base)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"The cost model returned an invalid estimate for {plan_id}")
    return value


def primary_plans(api, query, selected, captured_features, captured_prediction):
    plans = api.plans(query)
    selected_plan = next((plan for plan in plans if plan["id"] == selected), None)
    if selected_plan is None or not selected_plan.get("eligible"):
        raise ValueError(f"Captured selected route {selected} is not eligible under the bound runtime")
    primary = [plan for plan in plans if plan.get("eligible") and
               (plan.get("role") == "primary" or plan["id"] in PRIMARY_ROUTES)]
    ids = {plan["id"] for plan in primary}
    if selected not in ids:
        raise ValueError(f"Captured selected route {selected} is not an eligible primary route")
    if not primary:
        raise ValueError("No eligible primary access paths were returned")

    selected_features = selected_plan.get("estimated_work")
    validate_selected_features(captured_features, selected_features)
    idle = float(captured_features["operator_idle_seconds"])
    estimates = {}
    for plan in primary:
        features = dict(plan.get("estimated_work") or {})
        features["operator_idle_seconds"] = idle
        if plan["id"] == selected:
            # This is the exact score used by the final evaluator. It includes
            # the estimator's perf-counter read immediately after the recorded
            # activity snapshot; alternative scores use the shared snapshot.
            captured_prediction = float(captured_prediction or 0)
            if not captured_prediction:
                raise ValueError("Captured selected route is missing predicted_ms")
            reconstructed = estimate_at_captured_idle(api, plan["id"], features, idle)
            delta = abs(reconstructed - captured_prediction)
            if delta > max(1e-5, captured_prediction * 0.01):
                raise ValueError("Rebuilt selected estimate differs from the captured final-run prediction")
            estimates[plan["id"]] = captured_prediction
        else:
            estimates[plan["id"]] = estimate_at_captured_idle(api, plan["id"], features, idle)
    return primary, estimates, idle


def deterministic_order(query, question_id, operation_number, plans):
    serialized = query.model_dump()
    return sorted(plans, key=lambda plan: digest([
        ROUTE_ORDER_SALT, question_id, operation_number, serialized, plan["id"]
    ]))


def measure_operation(api, question, item, vector_archive):
    record = item["record"]
    trace = item["trace"]
    query, vector = restore_query(record, vector_archive)
    selected = record.get("selected")
    captured_signature = record.get("signature_sha256")
    if not captured_signature:
        raise ValueError("Captured answer operation is missing signature_sha256")
    if not math.isfinite(float(record.get("predicted_ms", float("nan")))):
        raise ValueError("Captured answer operation is missing a finite predicted_ms")
    plans, predictions, idle = primary_plans(
        api, query, selected, record.get("features"), record.get("predicted_ms")
    )
    order = deterministic_order(query, question["id"], trace.get("step", 1), plans)
    measurements = []
    for plan in order:
        try:
            result = api.execute(query, plan["id"], vector)
            signature_sha = digest(result["signature"])
            observed = float(result["observed_ms"])
            agrees = signature_sha == captured_signature
            predicted = predictions[plan["id"]]
            row = {
                "plan": plan["id"],
                "role": plan.get("role", "primary"),
                "status": "ok",
                "observed_ms": observed,
                "predicted_ms": predicted,
                "output_agrees": agrees,
                "signature_sha256": signature_sha,
                "work": result["work"],
                "vector_work": result["vector_work"],
                "error_ms": predicted - observed if agrees else None,
                "absolute_error_ms": abs(predicted - observed) if agrees else None,
                "absolute_percentage_error": abs(predicted - observed) / observed * 100
                if agrees and observed > 0 else None,
            }
        except Exception as error:
            row = {
                "plan": plan["id"],
                "role": plan.get("role", "primary"),
                "status": "error",
                "output_agrees": False,
                "error_type": type(error).__name__,
                "error": str(error)[:300],
                "predicted_ms": predictions[plan["id"]],
                "observed_ms": None,
                "error_ms": None,
                "absolute_error_ms": None,
                "absolute_percentage_error": None,
            }
        measurements.append(row)

    by_id = {measurement["plan"]: measurement for measurement in measurements}
    selected_measure = by_id.get(selected)
    complete = len(measurements) == len(plans) and all(
        item.get("status") == "ok" and item.get("output_agrees") for item in measurements
    )
    fastest = min(measurements, key=lambda item: (item["observed_ms"], item["plan"])) if complete else None
    selected_ms = selected_measure.get("observed_ms") if selected_measure and selected_measure.get("status") == "ok" else None
    fastest_ms = fastest["observed_ms"] if fastest else None
    regret = selected_ms / fastest_ms if complete and selected_ms is not None and fastest_ms and fastest_ms > 0 else None
    predicted_best = min(plans, key=lambda plan: (predictions[plan["id"]], plan["id"]))["id"]
    replay_selected_signature = selected_measure.get("signature_sha256") if selected_measure else None
    return {
        "question_id": question["id"],
        "category": question["category"],
        "subcategory": question.get("subcategory"),
        "evidence_mode": question.get("evidence_mode"),
        "answer_step": trace.get("step"),
        "operation_type": record["type"],
        "operation": query.model_dump(),
        "vector_key": record.get("vector_key"),
        "captured_selected": selected,
        "captured_predicted_ms": float(record["predicted_ms"]),
        "captured_observed_ms": record.get("observed_ms"),
        "captured_signature_sha256": captured_signature,
        "selected_signature_replayed": replay_selected_signature == captured_signature,
        "selected_idle_seconds": idle,
        "predicted_best_route": predicted_best,
        "predicted_selection_matches_selected": predicted_best == selected,
        "eligible_primary_routes": [plan["id"] for plan in plans],
        "measurement_order": [plan["id"] for plan in order],
        "measurements": measurements,
        "equivalent_outputs": complete,
        "fastest_route": fastest["plan"] if fastest else None,
        "selected_benchmark_ms": selected_ms,
        "fastest_ms": fastest_ms,
        "selected_exact_fastest": selected_ms == fastest_ms if complete else None,
        "within_20_percent": selected_ms <= fastest_ms * 1.2 if complete and selected_ms is not None and fastest_ms is not None else None,
        "regret": regret,
        "comparison_method": "One deterministic shuffled pass through eligible primary routes, including a fresh selected-route measurement. Comparisons are valid only when every route matches the captured result signature.",
    }


def open_vectors(question_id, evaluation_dir=EVALUATION):
    path = repo_path(evaluation_dir / "vectors" / "engine" / (digest(question_id)[:20] + ".npz"))
    if not path.is_file():
        return None
    return np.load(path, allow_pickle=False)


def summarize_operations(operations):
    valid = [item for item in operations if item["equivalent_outputs"]]
    regret = [item["regret"] for item in valid if item["regret"] is not None]
    errors = [measurement for item in operations for measurement in item["measurements"]
              if measurement.get("status") == "ok" and measurement.get("output_agrees")]
    selected_prediction_ok = [item for item in operations if item.get("predicted_selection_matches_selected") is not None]
    selected_best = sum(item["selected_exact_fastest"] is True for item in valid)
    within = sum(item["within_20_percent"] is True for item in valid)
    return {
        "answer_operations": len(operations),
        "fully_equivalent_operations": len(valid),
        "operations_with_incomplete_or_different_outputs": len(operations) - len(valid),
        "selected_exact_fastest_count": selected_best,
        "selected_exact_fastest_rate": selected_best / len(valid) if valid else None,
        "within_20_percent_count": within,
        "within_20_percent_rate": within / len(valid) if valid else None,
        "median_regret": median(regret) if regret else None,
        "mean_regret": mean(regret) if regret else None,
        "predicted_selection_matches": sum(item["predicted_selection_matches_selected"] for item in selected_prediction_ok),
        "predicted_selection_count": len(selected_prediction_ok),
        "predicted_selection_accuracy": sum(item["predicted_selection_matches_selected"] for item in selected_prediction_ok) / len(selected_prediction_ok) if selected_prediction_ok else None,
        "route_estimate_observations": len(errors),
        "median_absolute_error_ms": median(item["absolute_error_ms"] for item in errors) if errors else None,
        "mean_absolute_error_ms": mean(item["absolute_error_ms"] for item in errors) if errors else None,
        "median_absolute_percentage_error": median(item["absolute_percentage_error"] for item in errors if item["absolute_percentage_error"] is not None) if any(item["absolute_percentage_error"] is not None for item in errors) else None,
        "mean_absolute_percentage_error": mean(item["absolute_percentage_error"] for item in errors if item["absolute_percentage_error"] is not None) if any(item["absolute_percentage_error"] is not None for item in errors) else None,
    }


def route_counts(operations):
    selected = Counter(item["captured_selected"] for item in operations)
    measured = Counter(measurement["plan"] for item in operations for measurement in item["measurements"]
                       if measurement.get("status") == "ok")
    eligible = Counter(route for item in operations for route in item["eligible_primary_routes"])
    return {
        "selected": {route: selected.get(route, 0) for route in PRIMARY_ROUTES},
        "measured": {route: measured.get(route, 0) for route in PRIMARY_ROUTES},
        "eligible": {route: eligible.get(route, 0) for route in PRIMARY_ROUTES},
    }


def prediction_error_summary(operations):
    by_route = defaultdict(list)
    by_category = defaultdict(lambda: defaultdict(list))
    for operation in operations:
        for measurement in operation["measurements"]:
            if measurement.get("status") != "ok" or not measurement.get("output_agrees"):
                continue
            by_route[measurement["plan"]].append(measurement)
            by_category[operation["category"]][measurement["plan"]].append(measurement)

    def metrics(rows):
        abs_errors = [row["absolute_error_ms"] for row in rows if row.get("absolute_error_ms") is not None]
        percent_errors = [row["absolute_percentage_error"] for row in rows if row.get("absolute_percentage_error") is not None]
        signed_errors = [row["error_ms"] for row in rows if row.get("error_ms") is not None]
        return {
            "n": len(rows),
            "mae_ms": mean(abs_errors) if abs_errors else None,
            "median_absolute_error_ms": median(abs_errors) if abs_errors else None,
            "mean_absolute_percentage_error": mean(percent_errors) if percent_errors else None,
            "median_absolute_percentage_error": median(percent_errors) if percent_errors else None,
            "mean_signed_error_ms": mean(signed_errors) if signed_errors else None,
        }

    return {
        "overall_by_route": {route: metrics(by_route[route]) for route in PRIMARY_ROUTES},
        "by_category": {
            category: {route: metrics(by_category[category][route]) for route in PRIMARY_ROUTES}
            for category in sorted(NUMERICAL_CATEGORIES)
        },
    }


def run(version="v1", evaluation_dir=None, output_dir=None):
    evaluation_dir = evaluation_root(version, evaluation_dir)
    replay_dir = replay_root(version, output_dir)
    protocol = f"final-demo-route-replay-{version}"
    if repo_path(replay_dir).exists() and any(repo_path(replay_dir).iterdir()):
        raise ValueError(f"Refusing to overwrite prior replay artifacts in {replay_dir}")
    evaluation = validate_inputs(evaluation_dir)
    manifest = evaluation["manifest"]
    faiss.omp_set_num_threads(int(manifest["faiss_threads"]))
    api = EvidenceAPI(REPO, descriptor_path=str(DESCRIPTOR), verify=True)
    try:
        model_binding = validate_model(api, evaluation)
        questions_out = []
        operations_out = []
        matched_count = auxiliary_count = unmatched_trace_count = 0
        failed_answer_count = unclassified_count = 0

        for question in evaluation["questions"]:
            filename = digest(question["id"])[:20] + ".json"
            saved_path = require_file(evaluation_dir / "engine" / filename, f"captured engine response for {question['id']}")
            saved = read(saved_path)
            if saved.get("id") != question["id"] or saved.get("category") != question["category"]:
                raise ValueError(f"Captured engine response identity changed for {question['id']}")
            response = saved.get("response") or {}
            captured = saved.get("operations") or []
            matched, auxiliary, issues, failed_matches, unclassified = match_answer_operations(response, captured)
            matched_count += len(matched)
            auxiliary_count += len(auxiliary)
            unmatched_trace_count += len(issues)
            failed_answer_count += len(failed_matches)
            unclassified_count += len(unclassified)
            vector_archive = open_vectors(question["id"], evaluation_dir)
            per_question = []
            try:
                for answer_step in matched:
                    index = answer_step["capture_index"]
                    row = measure_operation(api, question, {
                        "trace": answer_step["trace"],
                        "record": captured[index],
                    }, vector_archive)
                    row["capture_index"] = index
                    row["match_method"] = answer_step["match_method"]
                    row["ambiguous_candidates"] = answer_step["ambiguous_candidates"]
                    per_question.append(row)
                    operations_out.append(row)
            finally:
                if vector_archive is not None:
                    vector_archive.close()

            auxiliary_details = [{
                "capture_index": index,
                "type": captured[index].get("type"),
                "selected": captured[index].get("selected"),
                "vector_key": captured[index].get("vector_key"),
                "reason": "Not matched to a returned answer step; treated as compilation or retrieval auxiliary work.",
            } for index in auxiliary]
            questions_out.append({
                "id": question["id"],
                "category": question["category"],
                "response_status": response.get("status"),
                "captured_execute_calls": len(captured),
                "returned_answer_steps": sum(step.get("execution_status") != "failed" for step in response.get("steps", [])) if response.get("status") == "ok" else 0,
                "matched_answer_operations": len(per_question),
                "auxiliary_execute_calls": len(auxiliary_details),
                "nonreturned_answer_steps": len(failed_matches),
                "unclassified_execute_calls": len(unclassified),
                "unmatched_answer_steps": issues,
                "nonreturned_answer_trace_steps": [
                    {"trace_step": item["trace"].get("step"), "capture_index": item["capture_index"],
                     "selected": item["trace"].get("selected"), "match_method": item["match_method"]}
                    for item in failed_matches
                ],
                "unclassified_calls": [
                    {"capture_index": index, "type": captured[index].get("type"),
                     "selected": captured[index].get("selected"),
                     "reason": "Could not safely distinguish this captured call from an answer operation or auxiliary work."}
                    for index in unclassified
                ],
                "auxiliary_calls": auxiliary_details,
                "operation_indexes": [row["capture_index"] for row in per_question],
            })

        operation_report = {
            "protocol": protocol,
            "questions": questions_out,
            "operations": operations_out,
            "matching": {
                "captured_execute_calls": sum(row["captured_execute_calls"] for row in questions_out),
                "matched_returned_answer_operations": matched_count,
                "classified_auxiliary_calls": auxiliary_count,
                "matched_nonreturned_answer_steps": failed_answer_count,
                "unclassified_execute_calls": unclassified_count,
                "unmatched_answer_trace_steps": unmatched_trace_count,
                "qualification": "Captured calls are called auxiliaries only when every successful answer trace for a successful response was matched; otherwise they remain unclassified.",
            },
        }
        categories = {
            category: [item for item in operations_out if item["category"] == category]
            for category in sorted(NUMERICAL_CATEGORIES)
        }
        report = {
            "protocol": protocol,
            "input_manifest_sha256": evaluation["manifest_sha256"],
            "qualification": (
                "One deterministic shuffled measurement pass per captured answer operation, including a fresh measurement of the selected route. "
                "Only eligible primary routes are included; scan reference paths are excluded. Timings are descriptive single-pass local observations, "
                "not repeated benchmarks, cold-start times, or inference latency. Estimate error is calculated only when a replayed route's signature "
                "matches the captured answer operation."
            ),
            "overall": summarize_operations(operations_out),
            "categories": {category: summarize_operations(rows) for category, rows in categories.items()},
            "route_counts": {
                "overall": route_counts(operations_out),
                "categories": {category: route_counts(rows) for category, rows in categories.items()},
            },
            "prediction_errors": prediction_error_summary(operations_out),
            "matching": operation_report["matching"],
            "model": {
                "identity": api.cost_model["identity"],
                "status": api.cost_model["status"],
                "model_family": api.cost_model.get("model_family"),
                "cost_binding_sha256": model_binding["binding_sha256"],
                "physical_contract_sha256": api.cost_model["compatibility_provenance"]["physical_contract_sha256"],
            },
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if repo_path(replay_dir).exists() and any(repo_path(replay_dir).iterdir()):
            raise ValueError(f"Replay artifacts appeared while this pass was running: {replay_dir}")
        output_manifest = {
            "protocol": protocol,
            "input_evaluation_manifest_sha256": evaluation["manifest_sha256"],
            "input_evaluation_complete_sha256": evaluation["complete_sha256"],
            "descriptor_sha256": sha(repo_path(DESCRIPTOR)),
            "cost_binding_sha256": model_binding["binding_sha256"],
            "cost_model_identity": api.cost_model["identity"],
            "script_sha256": sha(Path(__file__).resolve()),
            "routes": list(PRIMARY_ROUTES),
            "measurement_policy": "Deterministic shuffled, one pass per eligible primary route including selected route; no scan references.",
            "answer_operation_count": matched_count,
            "auxiliary_execute_call_count": auxiliary_count,
            "generated_at_utc": report["generated_at_utc"],
        }
        report["operations_sha256"] = digest(operation_report)
        output_manifest["report_sha256"] = digest(report)
        atomic_json(replay_dir / "manifest.json", output_manifest)
        atomic_json(replay_dir / "operations.json", operation_report)
        atomic_json(replay_dir / "report.json", report)
        print(json.dumps({
            "artifact_directory": str(replay_dir),
            "answer_operations": report["overall"]["answer_operations"],
            "fully_equivalent_operations": report["overall"]["fully_equivalent_operations"],
            "selected_exact_fastest_rate": report["overall"]["selected_exact_fastest_rate"],
            "within_20_percent_rate": report["overall"]["within_20_percent_rate"],
            "median_regret": report["overall"]["median_regret"],
            "route_counts": report["route_counts"]["overall"]["selected"],
        }, indent=2), flush=True)
    finally:
        api.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--evaluation-dir", type=Path, help="Completed evaluation directory; defaults to evaluation-<version>")
    parser.add_argument("--output-dir", type=Path, help="Replay artifact directory; defaults to route-replay-<version>")
    args = parser.parse_args()
    run(args.version, args.evaluation_dir, args.output_dir)
