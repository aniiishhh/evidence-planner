"""Recheck preserved development proposals without any model/network requests."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from evidence_planner.corpus_linking import table_source
from evidence_planner.grounded_tables import reconstruct_cells, reconstruct_table
from evidence_planner.pdf_tokens import digest, extract_region_tokens
from evidence_planner.text_indexing import atomic_json


def read(path):
    return json.loads(Path(path).read_text())


def main():
    cohort = read("artifacts/pdf-table-grounding-development.json")["results"]
    papers = {p["paper_id"]: p for p in read("data/corpus/manifest.json")["papers"]}
    extractions = {r["paper_id"]: r for r in read("artifacts/extraction-corpus.json")}
    sources, packs = {}, {}
    for item in cohort:
        paper = papers[item["paper_id"]]
        if paper["split"] != "development":
            raise ValueError("Cannot tune source-validation checks against evaluation tables")
        source = table_source(Path(extractions[paper["paper_id"]]["output"]) / "document.json", item["index"])
        for path in item["packs"]:
            pack = read(path)
            region = next(r for r in source["regions"] if r["page"] == pack["page"])
            if pack != extract_region_tokens(paper["pdf_path"], region, expected_sha256=paper["sha256"]):
                raise ValueError("Source word pack has changed")
            key = (paper["paper_id"], item["index"], pack["page"])
            sources[key], packs[key] = source, pack
    attempts = defaultdict(list)
    input_sha256 = {}
    for path in sorted(Path("docs/results").glob("pdf-table-layout-development-*-v1.json")):
        input_sha256[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        report = read(path)
        for result in report["results"]:
            key = (result["paper_id"], result["table_index"], result["page"])
            if key not in sources:
                raise ValueError("Proposal is outside the declared development cohort")
            record = {"run": str(path), "original_status": result["status"]}
            if result["status"] == "complete":
                pack, source = packs[key], sources[key]
                if (
                    result["token_pack_sha256"] != pack["sha256"]
                    or result["source_sha256"] != source["sha256"]
                ):
                    raise ValueError("Proposal source hash mismatch")
                reconstruct = reconstruct_cells if result["protocol"].endswith("v3") else reconstruct_table
                checks = reconstruct(pack, result["proposal"], captions=source["captions"])
                record.update(
                    accepted=len(checks["accepted"]),
                    rejected=len(checks["rejected"]),
                    reasons=dict(Counter(r["reason"] for r in checks["rejected"])),
                    checks=checks,
                )
            else:
                record.update(accepted=0, rejected=0, error_type=result.get("error_type"))
            attempts[key].append(record)
    results = []
    for key in sources:
        if not attempts[key]:
            raise ValueError("A development table has no recorded attempt")
        ordered = sorted(attempts[key], key=lambda a: (-a["accepted"], a["rejected"], a["run"]))
        best = ordered[0]
        results.append(
            {
                "paper_id": key[0],
                "table_index": key[1],
                "page": key[2],
                "attempts": [{k: v for k, v in a.items() if k != "checks"} for a in ordered],
                "selected_run": best["run"],
                "selected_candidates": best.get("checks", {}).get("accepted", []),
                "selected_unit_counts": best.get("checks", {}).get("unit_counts", {}),
                "status": "candidates_pending_source_adjudication"
                if best["accepted"]
                else "no_publishable_candidates",
            }
        )
    report = {
        "status": "development_diagnostic_complete_publication_pending",
        "selection_rule": "Most distinct candidates passing token/geometry/metadata checks; ties favor fewer refusals, then lexical run ID. Development only, not a frozen held-out method comparison or accuracy claim.",
        "input_sha256": input_sha256,
        "validation_implementation_sha256": hashlib.sha256(
            Path("src/evidence_planner/grounded_tables.py").read_bytes()
        ).hexdigest(),
        "network_requests": 0,
        "candidate_count": sum(len(r["selected_candidates"]) for r in results),
        "tables_with_candidates": sum(bool(r["selected_candidates"]) for r in results),
        "results": results,
        "qualification": "Model roles remain unverified. Numeric words and basic geometry are necessary but insufficient for correct metric/configuration association. Unresolved source scales are never normalized. Corpus, indexes and QA references remain unchanged. Unassigned numeric words can be metadata, not necessarily missed measurements.",
    }
    run_id = digest(report)[:16]
    atomic_json(f"docs/results/pdf-table-validation-development-{run_id}-v1.json", report)
    atomic_json("artifacts/pdf-table-validation-development.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("status", "candidate_count", "tables_with_candidates", "network_requests")
            }
        )
    )


if __name__ == "__main__":
    main()
