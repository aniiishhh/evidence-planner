"""M4 hardening: replay metadata without inference, or run the bounded six-table development check."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import pymupdf

from evidence_planner.provider import Voyager
from evidence_planner.revamp.reliable_tables import (
    PROMPT,
    PROTOCOL,
    Proposal,
    context_bundle,
    reconstruct_v2,
    repair_context_references,
    resolve_metadata,
    run_pipeline,
)
from evidence_planner.revamp.source_adapter import adapt, digest, read, sha
from evidence_planner.revamp.table_extraction import decimal_equal, prepare_case, reconstruct

BASE = Path("data/revamp/reliable-tables-v2")
OUT = Path("artifacts/reliable-tables-v2")
CODE = ["src/evidence_planner/revamp/reliable_tables.py", "scripts/ingest_reliable_tables.py",
        "tests/test_reliable_tables.py"]
SAMPLE = ["2401.13919v4-table-0", "2602.14296v1-table-1", "2602.14296v1-table-3",
          "2510.01524v1-table-2", "2307.13854v4-table-3", "2407.13032v1-table-2"]


def write(path, value, *, immutable=False):
    path = Path(path)
    encoded = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if immutable and path.exists():
        if path.read_text() != encoded:
            raise ValueError(f"Frozen candidate/input differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded)


def bindings():
    return {path: sha(path) for path in CODE}


def replay_metadata():
    old_path = Path("data/revamp/table-extraction-v1/manifest.json")
    old = read(old_path)
    cases = {c["region_id"]: c for c in read(old["inputs_path"])}
    cohort = read("data/revamp/pilot-v1/manifest.json")
    papers = {p["paper_id"]: p for p in cohort["papers"]}
    results = []
    for entry in old["tables"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Historical M4 candidate changed")
        previous = read(entry["path"])
        case = cases[entry["region_id"]]
        proposal, repairs = repair_context_references(case, previous["proposal"])
        current = resolve_metadata(case, reconstruct(case, proposal))
        # Every numerical value/uncertainty/missing entry must remain byte-for-byte unchanged.
        def facts(result):
            return [(v["source"]["word_ids"], {k: value for k, value in v["value"].items() if k != "unit"}) for v in result["accepted"]]
        if facts(previous) != facts(current):
            raise ValueError("Metadata replay changed a numerical source fact")
        current.update(protocol=PROTOCOL, reference_repairs=repairs, historical_source=entry,
                       context_bundle=context_bundle(case | {"paper": {"id": case["paper_id"], "title": papers[case["paper_id"]]["title"]}}))
        results.append(current)
    identity = digest({"old": sha(old_path), "bindings": bindings(), "results": results})
    outputs = []
    for result in results:
        path = Path("data/revamp/generations") / f"table-metadata-{identity[:16]}" / (result["region_id"] + ".json")
        write(path, result, immutable=True)
        outputs.append({"region_id": result["region_id"], "path": str(path), "sha256": sha(path)})
    report = {"protocol": PROTOCOL, "historical_manifest": str(old_path), "historical_manifest_sha256": sha(old_path),
              "bindings": bindings(), "outputs": outputs,
              "printed_values": sum(r["summary"]["printed_quantities"] for r in results),
              "unknown_units_before": old["totals"]["unknown_unit_quantities"],
              "unknown_units_after": sum(r["summary"]["unknown_unit_quantities"] for r in results),
              "unit_resolutions": sum(bool(v["unit_evidence"]) for r in results for v in r["accepted"]),
              "context_reference_repairs": sum(len(r["reference_repairs"]) for r in results),
              "unresolved_contexts": sum(len(r["context_issues"]) for r in results),
              "model_calls": 0, "numerical_source_facts_unchanged": True,
              "qualification": "Deterministic header-unit and exact-quote reference repairs only; implicit percentage scales remain unknown. Still staged, no new DB/vector generation."}
    write(BASE / "metadata-replay.json", report)
    return report


def prepare_sample():
    cohort = read("data/revamp/pilot-v1/manifest.json")
    inventory, panels = read(cohort["inventory_path"])["regions"], read(cohort["panel_views_path"])["views"]
    papers = {p["paper_id"]: p for p in cohort["papers"]}
    cases = []
    for pid in dict.fromkeys(r.rsplit("-table-", 1)[0] for r in SAMPLE):
        pack = adapt(papers[pid], inventory, panels)
        with pymupdf.open(pack["paper"]["pdf_path"]) as pdf:
            for region in pack["regions"]:
                if region["id"] not in SAMPLE:
                    continue
                a = next(a for a in pack["anchors"] if a["id"] == region["anchor_ids"][0])
                path = OUT / "images" / (region["id"] + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    pdf[a["page"] - 1].get_pixmap(clip=pymupdf.Rect(a["bbox_pdf_top_left"]), dpi=288).save(path)
                case = prepare_case(pack, region, path)
                case["paper"] = {"id": pid, "title": pack["paper"]["title"], "pdf_sha256": pack["paper"]["pdf_sha256"]}
                # Include a few actual setup/method passages as candidates, without claiming they describe baselines.
                chosen_refs = {c["source_ref"] for c in case["context"]}
                extra = [p for p in pack["passages"] if p["raw_text_refs"][0] not in chosen_refs and
                         any(term in " ".join(p["section_path"]).lower() for term in ("setup", "metric", "benchmark", "implementation"))]
                for passage in extra[:3]:
                    case["context"].append({"id": f"c{len(case['context'])}", "source_ref": passage["raw_text_refs"][0],
                                            "relation": "paper_context_candidate", "ambiguous": True,
                                            "text": passage["text"], "char_span": passage["char_span"],
                                            "section_path": passage["section_path"], "anchor_ids": passage["anchor_ids"]})
                cases.append(case)
    cases.sort(key=lambda c: SAMPLE.index(c["region_id"]))
    policy = {"protocol": PROTOCOL, "cases_sha256": digest(cases), "schema": Proposal.model_json_schema(), "prompt": PROMPT,
              "max_requests_per_table": 2, "selection": SAMPLE,
              "qualification": "Six-table development check across five papers, including two tables outside the previous M4 slice. Selected by layout, not success; no scoring references enter inference. Not a held-out paper benchmark."}
    write(OUT / "inputs.json", cases, immutable=True)
    write(OUT / "policy.json", policy, immutable=True)
    return cases


def run_case(case):
    saved = []
    api = Voyager(timeout=150)

    def send(payload):
        path = OUT / "responses" / (case["region_id"] + "--" + digest(payload)[:16] + ".json")
        if not path.exists():
            try:
                raw = api.request("chat/completions", payload, gateway_addons="off")
                saved = {"response": raw["response"], "elapsed_ms": raw["elapsed_ms"],
                         "gateway_headers": raw.get("gateway_headers")}
            except (httpx.HTTPError, RuntimeError) as error:
                saved = {"status": "request_failed", "error_type": type(error).__name__}
            write(path, saved | {"request_sha256": digest(payload), "source_sha256": digest(case)}, immutable=True)
        raw = read(path)
        if raw["source_sha256"] != digest(case):
            raise ValueError("Saved response has different source inputs")
        saved.append({"path": str(path), "sha256": sha(path)})
        return raw
    try:
        result = run_pipeline(case, send)
    finally:
        api.close()
    result["saved_responses"] = saved
    return result


def sample_report(results):
    results.sort(key=lambda r: SAMPLE.index(r["region_id"]))
    report = {"protocol": PROTOCOL, "bindings": bindings(), "inputs_sha256": sha(OUT / "inputs.json"),
              "policy_sha256": sha(OUT / "policy.json"),
              "outputs": [{"path": str(OUT / "results" / (r["region_id"] + ".json")),
                           "sha256": sha(OUT / "results" / (r["region_id"] + ".json"))} for r in results],
              "tables": len(results), "first_pass_source_checked": sum(r["attempts"][0]["status"] == "source_checked" for r in results),
              "final_source_checked": sum(r["status"] == "source_checked_candidate" for r in results),
              "partial": sum(r["status"] == "partial" for r in results), "quarantined": sum(r["status"] == "quarantined" for r in results),
              "logical_requests": sum(len(r["attempts"]) for r in results),
              "qualification": "Source/shape/coverage checks, not universal semantic accuracy. No manual intervention inside run. First-pass failures and automatic corrections retained. Existing M4 source sample is scored separately after all attempts."}
    write(BASE / "sample-run.json", report)
    return report


def run_sample():
    cases = prepare_sample()
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(run_case, case) for case in cases]):
            result = future.result()
            results.append(result)
            write(OUT / "results" / (result["region_id"] + ".json"), result)
            print(json.dumps({"table": result["region_id"], "status": result["status"], "requests": len(result["attempts"]),
                              "summary": result.get("summary"), "quality": result["quality"]}), flush=True)
    return sample_report(results)


def rebuild_sample():
    """Replay saved responses through current validation without any provider access."""
    results = []
    for case in read(OUT / "inputs.json"):
        saved = []
        def send(payload):
            path = OUT / "responses" / (case["region_id"] + "--" + digest(payload)[:16] + ".json")
            if not path.exists():
                raise AssertionError("Required response is not saved; replay never calls a model")
            raw = read(path)
            if raw["source_sha256"] != digest(case):
                raise AssertionError("Source case changed")
            saved.append({"path": str(path), "sha256": sha(path)})
            return raw
        result = run_pipeline(case, send)
        result["saved_responses"] = saved
        results.append(result)
        write(OUT / "results" / (case["region_id"] + ".json"), result)
    return sample_report(results)


def score_sample(*, save=True):
    def compact(text):
        return "".join(c for c in text.lower() if c.isalnum())
    reference = read(BASE / "scoring/sample.json")
    records = {rid: read(OUT / "results" / (rid + ".json"))["accepted"] for rid in SAMPLE}
    checks = []
    for target in reference["targets"]:
        matches = []
        for record in records[target["region_id"]]:
            row = record["row_label"]["text"] + " " + " ".join(f["source"]["text"] for f in record["fields"])
            if (decimal_equal(record["value"]["raw_decimal"], target["value"]) and
                all(compact(t) in compact(row) for t in target["row_contains"]) and
                all(compact(t) in compact(record["header"]["text"]) for t in target["column_contains"]) and
                (not target.get("uncertainty") or decimal_equal(record["value"]["uncertainty_token"], target["uncertainty"]))):
                matches.append(record["id"])
        checks.append({"target": target, "correct": bool(matches), "matched_cell_ids": matches})
    report = {"reference_sha256": sha(BASE / "scoring/sample.json"), "qualification": reference["qualification"],
              "targets": len(checks), "correct": sum(c["correct"] for c in checks), "checks": checks}
    if save:
        write(BASE / "source-sample-results.json", report)
    elif read(BASE / "source-sample-results.json") != report:
        raise ValueError("Saved source score differs from its reference/results")
    return {"targets": report["targets"], "correct": report["correct"]}


def check():
    metadata = read(BASE / "metadata-replay.json")
    sample = read(BASE / "sample-run.json")
    for report in (metadata, sample):
        if report["bindings"] != bindings():
            raise ValueError("Code/test binding changed")
        for entry in report["outputs"]:
            if sha(entry["path"]) != entry["sha256"]:
                raise ValueError("Saved result changed")
    if sha(metadata["historical_manifest"]) != metadata["historical_manifest_sha256"]:
        raise ValueError("Historical checkpoint changed")
    if sha(OUT / "inputs.json") != sample["inputs_sha256"] or sha(OUT / "policy.json") != sample["policy_sha256"]:
        raise ValueError("Frozen inference inputs changed")
    for case in read(OUT / "inputs.json"):
        for path, expected in ((case["pdf_path"], case["pdf_sha256"]), (case["document_path"], case["document_sha256"]),
                               (case["image_path"], case["image_sha256"])):
            if sha(path) != expected:
                raise ValueError("Source document/crop changed")
        result = read(OUT / "results" / (case["region_id"] + ".json"))
        for response in result["saved_responses"]:
            if sha(response["path"]) != response["sha256"]:
                raise ValueError("Saved model response changed")
        if result["status"] == "quarantined":
            continue
        payload_path = OUT / "responses" / (case["region_id"] + "--" + result["selected_request_sha256"][:16] + ".json")
        rebuilt = reconstruct_v2(case, read(payload_path))
        for key in ("accepted", "quality", "context_bundle", "summary"):
            if result[key] != rebuilt[key]:
                raise ValueError("Saved extraction differs from source reconstruction")
    return {"status": "verified", "network_calls": 0, "tables": sample["tables"], "source_sample": score_sample(save=False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run-sample", action="store_true")
    parser.add_argument("--rebuild-saved", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check()))
    elif args.rebuild_saved:
        replay_metadata()
        report = rebuild_sample()
        print(json.dumps({"tables": report["tables"], "first_pass_source_checked": report["first_pass_source_checked"],
                          "source_sample": score_sample(), "model_calls": 0}))
    elif args.prepare:
        print(json.dumps({"prepared": len(prepare_sample()), "model_calls": 0}))
    elif args.run_sample:
        print(json.dumps(run_sample(), indent=2))
    else:
        report = replay_metadata()
        print(json.dumps({k: report[k] for k in ("printed_values", "unknown_units_before", "unknown_units_after", "unit_resolutions", "context_reference_repairs", "model_calls")}))


if __name__ == "__main__":
    main()
