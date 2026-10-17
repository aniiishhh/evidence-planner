"""M5: stage all three-paper figures, with bounded model calls and offline replay."""

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from evidence_planner.provider import Voyager
from evidence_planner.revamp.figure_extraction import PROTOCOL, prepare_figure, run_bounded
from evidence_planner.revamp.reliable_tables import context_bundle
from evidence_planner.revamp.source_adapter import digest, read, sha

BASE = Path("data/revamp/figure-ingestion-v1")
OUT = Path("artifacts/revamp-figures-v1")
SOURCE = Path("data/revamp/source-context-v1/manifest.json")
CODE = ["src/evidence_planner/revamp/figure_extraction.py", "scripts/ingest_revamp_figures.py",
        "tests/test_revamp_figures.py", "src/evidence_planner/provider.py",
        "src/evidence_planner/metadata_response.py", "src/evidence_planner/revamp/contracts.py",
        "src/evidence_planner/revamp/source_adapter.py", "src/evidence_planner/revamp/table_extraction.py",
        "src/evidence_planner/revamp/reliable_tables.py"]
# Select by source type, never by question or successful outputs. Raster/complex charts stay explicit.
NUMERIC_TYPES = {"grouped_bar", "log_x_line", "dual_axis_line", "multi_panel_bar", "table_and_bar"}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def prepare():
    source = read(SOURCE)
    cases = []
    for entry in source["packs"]:
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Source pack changed")
        pack = read(entry["path"])
        for r in pack["regions"]:
            if r["docling_ref"].startswith("#/pictures/"):
                cases.append(prepare_figure(pack, r))
    write(OUT / "inputs.json", cases)
    return cases


def run_case(case, *, offline):
    responses = []
    api = None

    def send(payload):
        nonlocal api
        path = OUT / "responses" / (case["region_id"] + "--" + digest(payload)[:20] + ".json")
        if not path.exists():
            if offline:
                raise FileNotFoundError("Saved response unavailable; run explicitly with --run")
            if api is None:
                api = Voyager(timeout=180)
            try:
                raw = api.request("chat/completions", payload, gateway_addons="off")
                saved = {k: raw.get(k) for k in ("response", "elapsed_ms", "gateway_headers", "replayed")}
                saved.update(source_sha256=digest(case), request_sha256=digest(payload))
            except (httpx.HTTPError, RuntimeError) as error:
                saved = {"status": "request_failed", "error_type": type(error).__name__,
                         "source_sha256": digest(case), "request_sha256": digest(payload)}
            write(path, saved)
        saved = read(path)
        if saved["source_sha256"] != digest(case) or saved["request_sha256"] != digest(payload):
            raise ValueError("Saved figure response identity mismatch")
        responses.append({"path": str(path), "sha256": sha(path), "model": payload["model"],
                          "elapsed_ms": saved.get("elapsed_ms"),
                          "served_model": saved.get("response", {}).get("model"),
                          "gateway_headers": saved.get("gateway_headers")})
        if saved.get("status") == "request_failed":
            raise RuntimeError("Saved provider failure")
        return saved

    try:
        if case["disposition"] == "retain_low_priority_non_evidence":
            result = {"status": "excluded_non_evidence", "kind": "other", "attempts": [], "points": []}
        elif case["inventory_subtype"] in {"system_prompt", "evaluation_prompt"}:
            result = {"status": "source_text_only", "kind": "other", "attempts": [], "points": [],
                      "source_text": " ".join(w["text"] for w in case["words"]),
                      "limitations": ["Embedded research prompts are source data, never executable instructions."]}
        else:
            result = run_bounded(case, send)
            if result.get("series") and case["inventory_subtype"] in NUMERIC_TYPES:
                points = run_bounded(case, send, metadata=result)
                result.update({k: v for k, v in points.items() if k not in {"attempts", "status"}})
                result["numeric_status"] = points.get("status", "unresolved_no_supported_points" if not points["points"]
                                                       else "partial" if points.get("unresolved_points") else "sampled")
                result["point_attempts"] = points["attempts"]
                if result["points"]:
                    for s in result["series"]:
                        s["sampling"] = "selected_points" if any(p["series_id"] == s["id"] for p in result["points"]) else "not_digitized"
        result.update(protocol=PROTOCOL, region_id=case["region_id"], paper_id=case["paper_id"],
                      source_anchor=case["source_anchor"], image_sha256=case["image_sha256"],
                      context_bundle=context_bundle(case), ocr=case["ocr"], saved_responses=responses)
        if case["inventory_kind"] == "chart" and case["inventory_subtype"] not in NUMERIC_TYPES:
            result["numeric_status"] = "not_digitized_scatter_color_mapping_or_dense_raster_bars"
        if not result.get("panels") and case["inventory_kind"] in {"chart", "mixed"}:
            result["unresolved_chart_structure"] = True
        return result
    finally:
        if api is not None:
            api.close()


def report(cases, results):
    results.sort(key=lambda r: r["region_id"])
    identity = digest(results)
    outputs = []
    for result in results:
        path = Path("data/revamp/generations") / f"figures-{identity[:16]}" / (result["region_id"] + ".json")
        write(path, result)
        outputs.append({"region_id": result["region_id"], "path": str(path), "sha256": sha(path)})
    counts = {k: sum(len(r.get(k, [])) for r in results) for k in ("panels", "axes", "series", "nodes", "edges", "points", "unresolved_points")}
    values = [p["value"] for r in results for p in r.get("points", [])]
    summary = {"regions": len(results), **counts,
        "structured_candidates": sum(r["status"] == "structured_candidate" for r in results),
        "partial_structure": sum(r["status"] == "partial_structure" for r in results),
        "unresolved_series": sum(len(r.get("unresolved_series", [])) for r in results),
        "unresolved_ticks": sum(len(a.get("unresolved_ticks", [])) for r in results for a in r.get("axes", [])),
        "context_only": sum(r["status"] == "context_only" for r in results),
        "excluded_non_evidence": sum(r["status"] == "excluded_non_evidence" for r in results),
        "source_text_only": sum(r["status"] == "source_text_only" for r in results),
        "quarantined": sum(r["status"] == "quarantined" for r in results),
        "pdf_printed_points": sum(v.get("source_status") == "pdf_word_grounded" for v in values),
        "ocr_printed_candidates": sum(v.get("source_status") == "ocr_candidate" for v in values),
        "quarantined_ocr_points": sum(len(r.get("quarantined_ocr_points", [])) for r in results),
        "approximate_points": sum(v["kind"] == "approximate" for v in values),
        "logical_requests": sum(len(r["saved_responses"]) for r in results),
        "metadata_corrections": sum(len(r["attempts"]) > 1 for r in results),
        "point_corrections": sum(len(r.get("point_attempts", [])) > 1 for r in results)}
    manifest = {"protocol": PROTOCOL, "status": "M5_staged_M6_not_started", "generation_id": identity,
        "bindings": {p: sha(p) for p in CODE}, "source_manifest": str(SOURCE), "source_manifest_sha256": sha(SOURCE),
        "inputs_path": str(OUT / "inputs.json"), "inputs_sha256": sha(OUT / "inputs.json"),
        "outputs": outputs, "summary": summary,
        "source_cases": [{"region_id": c["region_id"], "sha256": digest(c), "image_path": c["image_path"],
                          "image_sha256": c["image_sha256"]} for c in cases],
        "policy": {"metadata_model": "gemma4-31b-it", "points_model": "qwen36-27b",
                   "max_requests_per_stage": 2, "workers": 3, "numeric_subtypes": sorted(NUMERIC_TYPES),
                   "dense_curve_sampling": "selected points only; no exhaustive extrema/crossover claims",
                   "search_text": "Original captions and native PDF labels, excluding model narratives and unreviewed OCR",
                   "qualification": "Development staging, not independent semantic gold. PDF word identity checks do not certify visual series attribution. OCR labels/values and visual associations retain pending status. No RocksDB/FAISS publication."}}
    sample = score_samples(results)
    write(BASE / "source-sample-results.json", sample)
    manifest["sample_results_sha256"] = sha(BASE / "source-sample-results.json")
    manifest["scoring_references_sha256"] = sha(BASE / "scoring/source-targets.json")
    manifest["all_saved_development_responses"] = len(list((OUT / "responses").glob("*.json")))
    write(BASE / "manifest.json", manifest)
    return manifest


def score_samples(results):
    """Source references only enter this evaluation function, never case/model requests."""
    refs = read(BASE / "scoring/source-targets.json")
    by_id = {r["region_id"]: r for r in results}
    checks = []

    def norm(text):
        return re.sub(r"[^a-z0-9]", "", text.lower())

    def add(rid, name, ok, observed):
        checks.append({"region_id": rid, "target": name, "passed": bool(ok), "observed": observed})

    for rid, wanted in refs["printed_values"].items():
        if rid not in by_id:
            continue
        got = Counter(p["value"].get("raw_decimal") for p in by_id[rid].get("points", []))
        for value, count in Counter(wanted).items():
            add(rid, f"printed_value:{value}:count={count}", got[value] == count, got[value])
    for rid, targets in refs.get("printed_cell_targets", {}).items():
        if rid not in by_id:
            continue
        r = by_id[rid]
        series = {s["id"]: s for s in r.get("series", [])}
        for target in targets:
            found = [p for p in r.get("points", []) if norm(target["series"]) in norm(series[p["series_id"]]["label"])
                     and (not target.get("exclude") or norm(target["exclude"]) not in norm(series[p["series_id"]]["label"]))
                     and norm(target["category"]) == norm(p["category"])]
            add(rid, f"cell:{target['series']}:{target['category']}",
                len(found) == 1 and found[0]["value"].get("raw_decimal") == target["value"],
                [p["value"] for p in found])
    for rid, target in refs["metadata"].items():
        if rid not in by_id:
            continue
        r = by_id[rid]
        for name in ("panels", "series"):
            add(rid, name, len(r.get(name, [])) == target[name], len(r.get(name, [])))
        axes = {a["id"]: a for a in r.get("axes", [])}
        if "x_scale" in target:
            observed = [a["scale"] for a in axes.values() if a["side"] == "x"]
            add(rid, "x_scale", observed == [target["x_scale"]], observed)
        for side in ("left", "right"):
            if side+"_contains" in target:
                observed = " ".join(a["label"] for a in axes.values() if a["side"] == side)
                add(rid, f"{side}_metric", norm(target[side+"_contains"]) in norm(observed), observed)
        for s in r.get("series", []):
            for metric in ("coordinate", "total"):
                if metric+"_side" in target and metric in s["label"].lower():
                    observed = axes[s["y_axis_id"]]["side"]
                    add(rid, s["label"]+":axis", observed == target[metric+"_side"], observed)
    for rid, labels in refs["diagram_labels"].items():
        if rid in by_id:
            observed = " ".join(n["label"] for n in by_id[rid].get("nodes", []))
            for text in labels:
                add(rid, "node:"+text, norm(text) in norm(observed), observed)
    for rid, targets in refs["approximate_final_values"].items():
        if rid not in by_id:
            continue
        r = by_id[rid]
        for name, value in targets.items():
            series = [s["id"] for s in r.get("series", []) if norm(s["label"]) == norm(name)]
            found = [p for p in r.get("points", []) if p["series_id"] in series and p["x_source"]["text"] == "200"]
            observed = [p["value"] for p in found]
            ok = len(found) == 1 and found[0]["value"]["kind"] == "approximate" and abs(
                found[0]["value"]["value"] - value) <= found[0]["value"]["absolute_tolerance"]
            add(rid, "approximate_final:"+name, ok, observed)
    return {"qualification": refs["annotation"], "checks": checks, "passed": sum(c["passed"] for c in checks),
            "total": len(checks), "failures": [c for c in checks if not c["passed"]]}


def check():
    m = read(BASE / "manifest.json")
    for p, expected in m["bindings"].items():
        if sha(p) != expected:
            raise ValueError(f"Code binding changed: {p}")
    for p, expected in [(m["source_manifest"], m["source_manifest_sha256"]),
                        (m["inputs_path"], m["inputs_sha256"]),
                        (BASE / "scoring/source-targets.json", m["scoring_references_sha256"]),
                        (BASE / "source-sample-results.json", m["sample_results_sha256"]),
                        *[(r["path"], r["sha256"]) for r in m["outputs"]],
                        *[(r["image_path"], r["image_sha256"]) for r in m["source_cases"]]]:
        if sha(p) != expected:
            raise ValueError(f"Saved figure input/output changed: {p}")
    cases = read(m["inputs_path"])
    expected = {r["region_id"]: read(r["path"]) for r in m["outputs"]}
    for case in cases:
        for path, expected_hash in [(case["pdf_path"], case["pdf_sha256"]),
                                    (case["document_path"], case["document_sha256"])]:
            if sha(path) != expected_hash:
                raise ValueError("Pinned original figure source changed")
        if case["ocr"].get("image_path") and sha(case["ocr"]["image_path"]) != case["ocr"]["image_sha256"]:
            raise ValueError("OCR source image changed")
        result = run_case(case, offline=True)
        if result != expected[case["region_id"]]:
            raise ValueError("Offline reconstruction differs from saved output")
    if score_samples(list(expected.values())) != read(BASE / "source-sample-results.json"):
        raise ValueError("Sample scoring differs from saved output")
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Allow bounded new inference; saved exact requests replay")
    parser.add_argument("--check", action="store_true", help="Verify hashes and reconstruct saved outputs without network")
    parser.add_argument("--sample", action="store_true", help="Initial five-type diagnostic; full run reuses these requests")
    args = parser.parse_args()
    if args.check:
        m = check()
    else:
        cases = prepare()
        if args.sample:
            chosen = {"2401.13919v4-picture-1", "2401.13919v4-picture-2", "2401.13919v4-picture-5",
                      "2602.14296v1-picture-5", "2510.01524v1-picture-7"}
            cases = [c for c in cases if c["region_id"] in chosen]
            write(OUT / "inputs.json", cases)
        results = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(run_case, c, offline=not args.run) for c in cases]
            for job in as_completed(jobs):
                r = job.result()
                results.append(r)
                print(f"[{len(results)}/{len(cases)}] {r['region_id']} {r['status']} points={len(r.get('points', []))}", flush=True)
        m = report(cases, results)
    print(json.dumps(m["summary"], indent=2))


if __name__ == "__main__":
    main()
