"""Recover and classify the frozen development source cohort, restartably."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from evidence_planner.corpus_linking import table_source
from evidence_planner.geometric_tables import GRID_PROTOCOL, recover_grid
from evidence_planner.grid_roles import ROLE_PROTOCOL, request_roles
from evidence_planner.pdf_tokens import digest, extract_region_tokens
from evidence_planner.provider import Voyager
from evidence_planner.text_indexing import atomic_json


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roles", action="store_true")
    args = parser.parse_args()
    cohort = read("artifacts/pdf-table-grounding-development.json")["results"]
    papers = {p["paper_id"]: p for p in read("data/corpus/manifest.json")["papers"]}
    extractions = {r["paper_id"]: r for r in read("artifacts/extraction-corpus.json")}
    configuration = {
        "protocols": [GRID_PROTOCOL, ROLE_PROTOCOL],
        "model": "gemma4-31b-it",
        "implementations": {
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (
                "src/evidence_planner/geometric_tables.py",
                "src/evidence_planner/grid_roles.py",
                "src/evidence_planner/pdf_tokens.py",
                "src/evidence_planner/provider.py",
            )
        },
    }
    folder = Path("data/cache/geometric-tables") / digest(configuration)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    for file in configuration["implementations"]:
        target = folder / "source" / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(file).read_bytes())
    entries = []
    for item in cohort:
        paper = papers[item["paper_id"]]
        if paper["split"] != "development":
            raise ValueError("Development-only source repair")
        source = table_source(Path(extractions[paper["paper_id"]]["output"]) / "document.json", item["index"])
        for path in item["packs"]:
            pack = read(path)
            region = next(r for r in source["regions"] if r["page"] == pack["page"])
            if pack != extract_region_tokens(paper["pdf_path"], region, expected_sha256=paper["sha256"]):
                raise ValueError("Source token pack changed")
            grid = recover_grid(Path(paper["pdf_path"]), pack)
            entry = {
                "paper_id": paper["paper_id"],
                "table_index": item["index"],
                "pack": path,
                "source": source["source_document"],
                "source_sha256": source["sha256"],
                "grid": grid,
            }
            entries.append(entry)

    def process(entry):
        if not args.roles:
            return entry
        target = folder / f"{digest([entry['grid']['sha256'], entry['source_sha256']])}.json"
        if target.exists():
            return read(target)
        pack = read(entry["pack"])
        source = table_source(entry["source"], entry["table_index"])
        provider = Voyager(timeout=120)
        try:
            entry["role_report"] = request_roles(pack, entry["grid"], source["captions"], provider)
            entry["role_status"] = "complete"
        except (ValueError, RuntimeError, httpx.HTTPError) as error:
            entry.update(role_status="failed", error_type=type(error).__name__)
        finally:
            provider.close()
        atomic_json(target, entry)
        return entry

    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(process, entry) for entry in entries]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                json.dumps(
                    {
                        "done": len(results),
                        "total": len(entries),
                        "paper": result["paper_id"],
                        "role_status": result.get("role_status", "not_requested"),
                    }
                ),
                flush=True,
            )
    report = {
        "configuration": configuration,
        "results": sorted(results, key=lambda r: r["paper_id"]),
        "qualification": "Development source-only geometric recovery and optional bounded role inference. No QA predictions or independent accuracy labels.",
    }
    run = digest([configuration, args.roles])[:16]
    atomic_json(folder / f"run-{run}.json", report)
    atomic_json("artifacts/geometric-grid-development.json", report)
    atomic_json(f"docs/results/geometric-grid-development-{run}-v1.json", report)


if __name__ == "__main__":
    main()
