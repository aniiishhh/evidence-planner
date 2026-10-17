"""M4: bounded table-only VLM ingestion, with source-grounded reconstruction; no DB publication."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import pymupdf

from evidence_planner.provider import Voyager
from evidence_planner.revamp.source_adapter import digest, read, resolve, sha
from evidence_planner.revamp.table_extraction import (
    PROMPT,
    PROTOCOL,
    TableProposal,
    decimal_equal,
    messages,
    parse_response,
    prepare_case,
    reconstruct,
    reconstruct_saved,
)

BASE = Path("data/revamp/table-extraction-v1")
OUT = Path("artifacts/revamp-tables-v1")
SOURCE = Path("data/revamp/source-context-v1/manifest.json")
SETTINGS = {"model": "qwen36-27b", "fallback": "qwen3-vl-32b", "temperature": 0,
            "max_tokens": 10000, "gateway_addons": "off", "max_attempts_per_table": 2, "workers": 3}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    temp = path.with_suffix(".tmp")
    temp.write_text(encoded)
    temp.replace(path)


def prepare():
    source = read(SOURCE)
    cases = []
    for entry in source["packs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Pinned M3 source pack changed")
        pack = read(entry["path"])
        if sha(pack["paper"]["pdf_path"]) != pack["paper"]["pdf_sha256"]:
            raise ValueError("Pinned PDF changed")
        with pymupdf.open(pack["paper"]["pdf_path"]) as pdf:
            for region in pack["regions"]:
                if not region["docling_ref"].startswith("#/tables/"):
                    continue
                anchor = next(a for a in pack["anchors"] if a["id"] == region["anchor_ids"][0])
                image = OUT / (region["id"] + ".png")
                image.parent.mkdir(parents=True, exist_ok=True)
                if not image.exists():
                    pdf[anchor["page"] - 1].get_pixmap(clip=pymupdf.Rect(anchor["bbox_pdf_top_left"]), dpi=288).save(image)
                cases.append(prepare_case(pack, region, image))
    protocol = {"protocol": PROTOCOL, "settings": SETTINGS, "source_descriptor_sha256": sha(SOURCE),
                "prompt": PROMPT, "schema": TableProposal.model_json_schema(),
                "cases_sha256": digest(cases), "source_sample_sha256": sha(BASE / "scoring/source-sample.json"),
                "sample_policy": "Source/agent-authored development sample frozen before calls. Never supplied to model. No independent human gold or whole-PDF recall claim."}
    for path, value in ((OUT / "inputs.json", cases), (OUT / "protocol.json", protocol)):
        if path.exists() and read(path) != value:
            raise ValueError(f"Frozen inference inputs changed: {path}")
        write(path, value)
    return cases, protocol


def request_case(case, model, *, constrained=False, fixed_width=False):
    request = {"model": model, "messages": messages(case), "temperature": 0, "max_tokens": SETTINGS["max_tokens"]}
    if model.startswith("qwen36-"):
        request["reasoning_effort"] = "none"
    if constrained:
        schema = TableProposal.model_json_schema()
        aliases = [w["alias"] for w in case["words"]]
        for definition in schema["$defs"].values():
            for name, prop in definition.get("properties", {}).items():
                if name.endswith("_tokens"):
                    prop["items"] = {"type": "string", "enum": aliases}
                elif name == "cells":
                    prop["items"]["items"] = {"type": "string", "enum": aliases}
        if fixed_width:
            raw_table = resolve(read(case["document_path"]), case["source_anchor"]["docling_ref"])
            width = raw_table["data"]["num_cols"]
            for prop in (schema["$defs"]["TableBlock"]["properties"]["columns"], schema["$defs"]["TableRow"]["properties"]["cells"]):
                prop["minItems"] = prop["maxItems"] = width
        request["response_format"] = {"type": "json_schema", "json_schema": {"name": "source_table", "strict": True, "schema": schema}}
        request["messages"].append({"role": "user", "content": "This is a bounded format correction. Every row.cells must include ALL declared columns, INCLUDING the label column even though label_tokens also repeats that label. For example, three columns means three cell arrays, not two. Every *_tokens entry must be a supplied wNN ID, never a transcribed word. A context quote must appear in the exact cNN paragraph you cite; otherwise use context_id null. Do not invent or alter source data."})
    request_id = digest(request)
    path = OUT / "responses" / f"{case['region_id']}--{model}--{request_id[:16]}.json"
    if path.exists():
        return read(path), str(path), True
    api = Voyager(timeout=150)
    started = perf_counter()
    result = {"region_id": case["region_id"], "model": model, "request_sha256": request_id,
              "source_input_sha256": digest(case)}
    try:
        response = api.request("chat/completions", request, gateway_addons="off")
        result.update(status="response_received", response=response["response"],
                      gateway_headers=response.get("gateway_headers"), replayed=response["replayed"],
                      request_elapsed_ms=response["elapsed_ms"])
    except Exception as error:
        result.update(status="request_failed", error_type=type(error).__name__,
                      error="Provider request failed; response body omitted")
    finally:
        api.close()
    result["wall_ms"] = (perf_counter() - started) * 1000
    write(path, result)
    return result, str(path), False


def run_case(case, *, constrained=False, fixed_width=False):
    attempts, best = [], None
    for model in ((SETTINGS["model"],) if constrained else (SETTINGS["model"], SETTINGS["fallback"])):
        raw, path, saved = request_case(case, model, constrained=constrained, fixed_width=fixed_width)
        attempt = {"path": path, "sha256": sha(path), "model": model,
                   "saved_response": saved, "request_sha256": raw["request_sha256"]}
        try:
            if raw["status"] != "response_received":
                raise ValueError("Request failed")
            result = reconstruct(case, parse_response(raw))
            attempt["status"] = "validated"
            attempt["summary"] = result["summary"]
            # Source/format-driven fallback only; scoring answers never select a retry.
            if best is None or len(result["accepted"]) > len(best["accepted"]):
                best = result | {"chosen_response_path": path, "model": model}
            count = len(result["accepted"]) + len(result["unresolved"])
            if count and len(result["unresolved"]) <= max(2, .15 * count):
                attempts.append(attempt)
                break
            attempt["retry_reason"] = "too_many_unresolved_source_or_geometry_checks"
        except (ValueError, KeyError, TypeError, IndexError) as error:
            attempt.update(status="invalid_or_failed", reason_type=type(error).__name__,
                           reason=str(error)[:240])
        attempts.append(attempt)
    if best is None:
        best = {"protocol": PROTOCOL, "region_id": case["region_id"], "paper_id": case["paper_id"],
                "status": "unresolved_all_attempts", "accepted": [], "unresolved": [], "cells": [],
                "summary": {"visual_rows": 0, "source_grounded_rows": 0, "accepted_quantities": 0, "printed_quantities": 0,
                            "missing_quantities": 0, "unknown_unit_quantities": 0, "duplicate_cell_proposals": 0, "unresolved_cells": 0}}
    best["attempts"] = attempts
    best["status"] = "table_candidate_not_published" if best["accepted"] else "unresolved_all_attempts"
    return best


def recover_saved(cases, protocol):
    correction = {"protocol": "revamp-m4-bounded-format-correction-v1", "settings": SETTINGS,
                  "max_additional_requests_per_invalid_table": 1,
                  "reason": "Initial plain-JSON outputs sometimes transcribe labels instead of word IDs or omit the duplicated label column; reject those proposals. Enforce word IDs with native schema on one bounded correction. Reconstruct saved outputs with explicit unit/context demotion without new calls.",
                  "source_inputs_sha256": digest(cases), "code_sha256": sha(__file__)}
    write(OUT / "correction-protocol.json", correction)
    results = []
    pending = []
    for case in cases:
        path = OUT / "reconstructions" / (case["region_id"] + ".json")
        original = read(path)
        valid, attempts = [], original["attempts"]
        for attempt in attempts:
            raw = read(attempt["path"])
            try:
                result = reconstruct(case, parse_response(raw))
                valid.append(result | {"chosen_response_path": attempt["path"], "model": raw["model"]})
            except (ValueError, KeyError, TypeError, IndexError):
                continue
        best = max(valid, key=lambda r: len(r["accepted"]), default=None)
        if best and best["accepted"] and len(best["unresolved"]) <= max(2, .15 * (len(best["accepted"]) + len(best["unresolved"]))):
            best.update(attempts=attempts, status="table_candidate_not_published")
            results.append(best)
        else:
            pending.append((case, best, attempts))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(run_case, case, constrained=True): (case, best, attempts) for case, best, attempts in pending}
        for future in as_completed(jobs):
            case, best, attempts = jobs[future]
            corrected = future.result()
            chosen = corrected if best is None or len(corrected["accepted"]) >= len(best["accepted"]) else best
            chosen.update(attempts=attempts + corrected["attempts"], status="table_candidate_not_published" if chosen["accepted"] else "unresolved_all_attempts")
            results.append(chosen)
            print(json.dumps({"corrected_table": case["region_id"], "summary": chosen["summary"]}), flush=True)
    report = publish(cases, protocol, results)
    report.update(correction_protocol_path=str(OUT / "correction-protocol.json"), correction_protocol_sha256=sha(OUT / "correction-protocol.json"))
    write(BASE / "manifest.json", report)
    return report


def finalize_saved(cases, protocol):
    """Reconstruct all saved attempts once; no model calls or scoring-based selection."""
    results = []
    for case in cases:
        valid, attempts = [], []
        for path in sorted((OUT / "responses").glob(case["region_id"] + "--*.json")):
            raw = read(path)
            if raw["source_input_sha256"] != digest(case):
                raise ValueError("Response belongs to another source case")
            attempt = {"path": str(path), "sha256": sha(path), "model": raw["model"],
                       "request_sha256": raw["request_sha256"], "served_model": raw.get("response", {}).get("model")}
            try:
                result = reconstruct_saved(case, raw)
                attempt.update(status="validated", summary=result["summary"])
                if result.get("layout_recovery"):
                    attempt["status"] = "strict_rejected_then_source_label_grounded"
                valid.append(result | {"chosen_response_path": str(path), "model": raw["model"]})
            except (ValueError, KeyError, TypeError, IndexError) as error:
                attempt.update(status="invalid_or_failed", reason_type=type(error).__name__, reason=str(error)[:240])
            attempts.append(attempt)
        best = max(valid, key=lambda r: (len(r["accepted"]), -len(r["unresolved"])), default=None)
        if best is None:
            best = {"protocol": PROTOCOL, "region_id": case["region_id"], "paper_id": case["paper_id"],
                    "accepted": [], "cells": [], "unresolved": [], "summary": {
                        "visual_rows": 0, "source_grounded_rows": 0, "accepted_quantities": 0,
                        "printed_quantities": 0, "missing_quantities": 0, "unknown_unit_quantities": 0, "duplicate_cell_proposals": 0, "unresolved_cells": 0}}
        best.update(attempts=attempts, status="table_candidate_not_published" if best["accepted"] else "unresolved_all_attempts")
        results.append(best)
    report = publish(cases, protocol, results)
    for name in ("correction-protocol.json", "initial-pass-report.json"):
        path = OUT / name
        if path.exists():
            report.setdefault("development_artifacts", {})[str(path)] = sha(path)
    report["correction_policy"] = "Initial plain JSON plus fallback retained. One native-schema correction for invalid tables. One final width-constrained correction only where row width still invalid, using Docling column count. Literal labels may be grounded through a separately logged unique-source matching adapter after strict rejection; numerical cells never change. Source-check acceptance count selects saved candidates; scoring targets never select requests or outputs. This is development, not an independent model evaluation."
    write(BASE / "manifest.json", report)
    return report


def compact(text):
    return "".join(c for c in text.lower() if c.isalnum())


def score_sample(results):
    # Only called AFTER all extraction attempts; never imported by prompt assembly.
    reference = read(BASE / "scoring/source-sample.json")
    by_region = {r["region_id"]: r for r in results}
    checks = []
    for target in reference["targets"]:
        records = by_region[target["region_id"]]["accepted"]
        def value_matches(record):
            if target["value"] is None:
                return record["value"]["kind"] == "missing"
            return decimal_equal(record["value"]["raw_decimal"], target["value"])
        value_candidates = [r for r in records if value_matches(r)]
        attributed = [r for r in value_candidates
                      if all(compact(t) in compact(r["row_label"]["text"] + " " + " ".join(f["source"]["text"] for f in r["fields"])) for t in target["row_contains"])
                      and all(compact(t) in compact(r["header"]["text"]) for t in target["column_contains"])]
        uncertainty = target.get("uncertainty")
        matched = [r for r in attributed if uncertainty is None or decimal_equal(r["value"]["uncertainty_token"], uncertainty)]
        checks.append({"id": target["id"], "region_id": target["region_id"], "expected": target,
                       "value_recovered_anywhere_in_table": bool(value_candidates), "attribution_correct": bool(attributed),
                       "complete_target": bool(matched), "matched_cell_ids": [r["id"] for r in matched]})
    return {"policy": reference["qualification"], "checks": checks,
            "summary": {"targets": len(checks), "values_recovered_anywhere_in_table": sum(c["value_recovered_anywhere_in_table"] for c in checks),
                        "correct_row_and_column": sum(c["attribution_correct"] for c in checks),
                        "complete_targets": sum(c["complete_target"] for c in checks)}}


def publish(cases, protocol, results):
    sample = score_sample(results)
    bindings = {path: sha(path) for path in ("src/evidence_planner/revamp/table_extraction.py", "scripts/ingest_revamp_tables.py",
                "tests/test_revamp_table_extraction.py")}
    identity = digest({"protocol": protocol, "results": results, "bindings": bindings})
    generation = Path("data/revamp/generations") / f"tables-{identity[:16]}"
    outputs = []
    for result in sorted(results, key=lambda r: r["region_id"]):
        path = generation / (result["region_id"] + ".json")
        if path.exists() and read(path) != result:
            raise ValueError("Refusing to replace an immutable table candidate")
        if not path.exists():
            write(path, result)
        outputs.append({"region_id": result["region_id"], "path": str(path), "sha256": sha(path), "summary": result["summary"]})
    write(OUT / "source-sample-results.json", sample)
    report = {"protocol": PROTOCOL, "status": "M4_complete_M5_not_started", "generation_id": identity,
              "source_descriptor": str(SOURCE), "source_descriptor_sha256": sha(SOURCE), "bindings": bindings,
              "protocol_path": str(OUT / "protocol.json"), "protocol_sha256": sha(OUT / "protocol.json"),
              "inputs_path": str(OUT / "inputs.json"), "inputs_sha256": sha(OUT / "inputs.json"),
              "sample_results_path": str(OUT / "source-sample-results.json"), "sample_results_sha256": sha(OUT / "source-sample-results.json"),
              "sample_summary": sample["summary"], "tables": outputs,
              "totals": {"tables": len(results), "tables_with_accepted_quantities": sum(bool(r["accepted"]) for r in results),
                         **{key: sum(r["summary"][key] for r in results) for key in ("visual_rows", "source_grounded_rows", "accepted_quantities", "printed_quantities", "missing_quantities", "unknown_unit_quantities", "duplicate_cell_proposals", "unresolved_cells")},
                         "attempts": sum(len(r["attempts"]) for r in results)},
              "qualification": "Three-paper development ingestion. Word/geometry validation is not universal semantic correctness. Sample is source/agent authored, not independent gold. No chart/figure interpretation, new database, vectors or query-engine activation."}
    write(BASE / "manifest.json", report)
    return report


def check():
    report = read(BASE / "manifest.json")
    for path, expected in report["bindings"].items():
        if sha(path) != expected:
            raise ValueError("M4 code/test binding changed")
    for path, expected in report.get("development_artifacts", {}).items():
        if sha(path) != expected:
            raise ValueError("Development protocol/report changed")
    for path_key, sha_key in (("source_descriptor", "source_descriptor_sha256"), ("protocol_path", "protocol_sha256"),
                              ("inputs_path", "inputs_sha256"), ("sample_results_path", "sample_results_sha256")):
        if sha(report[path_key]) != report[sha_key]:
            raise ValueError("Saved M4 input/report changed")
    cases = {c["region_id"]: c for c in read(report["inputs_path"])}
    results = []
    for output in report["tables"]:
        if sha(output["path"]) != output["sha256"]:
            raise ValueError("M4 candidate changed")
        result = read(output["path"])
        case = cases[result["region_id"]]
        for path_key, sha_key in (("pdf_path", "pdf_sha256"), ("image_path", "image_sha256"), ("document_path", "document_sha256")):
            if sha(case[path_key]) != case[sha_key]:
                raise ValueError("Pinned table source changed")
        for attempt in result["attempts"]:
            if sha(attempt["path"]) != attempt["sha256"]:
                raise ValueError("Saved model response changed")
        if result.get("chosen_response_path"):
            rebuilt = reconstruct_saved(case, read(result["chosen_response_path"]))
            for key in ("accepted", "cells", "unresolved", "duplicate_candidates", "summary"):
                if rebuilt[key] != result[key]:
                    raise ValueError("Saved reconstruction differs from original source/response")
        results.append(result)
    if score_sample(results) != read(report["sample_results_path"]):
        raise ValueError("Source sample score changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--repair-invalid", action="store_true", help="One bounded native-schema correction per invalid table; reuse other saved outputs")
    parser.add_argument("--finalize-saved", action="store_true", help="Rebuild candidates/checkpoint from saved responses only, without inference")
    parser.add_argument("--run-initial", action="store_true", help="Explicitly reproduce the historical initial plain-JSON phase")
    args = parser.parse_args()
    if args.check or ((BASE / "manifest.json").exists() and not any((args.prepare_only, args.repair_invalid, args.finalize_saved, args.run_initial))):
        report = check()
    else:
        cases, protocol = prepare()
        if args.prepare_only:
            print(json.dumps({"tables": len(cases), "status": "source_inputs_frozen_no_calls"}))
            return
        if args.finalize_saved:
            report = finalize_saved(cases, protocol)
            print(json.dumps({"status": report["status"], "totals": report["totals"], "source_sample": report["sample_summary"]}, indent=2))
            return
        if args.repair_invalid:
            report = recover_saved(cases, protocol)
            print(json.dumps({"status": report["status"], "totals": report["totals"], "source_sample": report["sample_summary"]}, indent=2))
            return
        results = []
        with ThreadPoolExecutor(max_workers=SETTINGS["workers"]) as pool:
            futures = [pool.submit(run_case, case) for case in cases]
            for job in as_completed(futures):
                result = job.result()
                results.append(result)
                write(OUT / "reconstructions" / (result["region_id"] + ".json"), result)
                print(json.dumps({"table": result["region_id"], "summary": result["summary"],
                                  "attempt_statuses": [a["status"] for a in result["attempts"]]}), flush=True)
        report = publish(cases, protocol, results)
    print(json.dumps({"status": report["status"], "totals": report["totals"], "source_sample": report["sample_summary"]}, indent=2))


if __name__ == "__main__":
    main()
