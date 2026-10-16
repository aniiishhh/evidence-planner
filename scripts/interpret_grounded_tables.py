"""Development-only table repair; preserve automatic corpus and all refusals."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from evidence_planner.corpus_linking import table_source
from evidence_planner.grounded_tables import LAYOUT_PROTOCOL, propose_table
from evidence_planner.pdf_tokens import digest, extract_region_tokens
from evidence_planner.provider import Voyager
from evidence_planner.text_indexing import atomic_json


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2, choices=[1, 2])
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--paper", action="append", default=[])
    parser.add_argument("--model", choices=["qwen3-vl-32b", "gemma4-31b-it"], default="qwen3-vl-32b")
    args = parser.parse_args()
    if args.limit < 1 or args.limit > 6:
        raise ValueError("This development cohort contains exactly six source tables")
    cohort = [
        r
        for r in read("artifacts/pdf-table-grounding-development.json")["results"]
        if not args.paper or r["paper_id"] in args.paper
    ][: args.limit]
    if not cohort:
        raise ValueError("Select a paper in the source-only development cohort")
    papers = {p["paper_id"]: p for p in read("data/corpus/manifest.json")["papers"]}
    extractions = {r["paper_id"]: r for r in read("artifacts/extraction-corpus.json")}
    configuration = {
        "protocol": LAYOUT_PROTOCOL,
        "model": args.model,
        "gateway_addons": "off",
        "implementations": {
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (
                "src/evidence_planner/pdf_tokens.py",
                "src/evidence_planner/grounded_tables.py",
                "src/evidence_planner/corpus_linking.py",
                "src/evidence_planner/language.py",
                "src/evidence_planner/provider.py",
            )
        },
    }
    folder = Path("data/cache/pdf-table-layout") / digest(configuration)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    for file in configuration["implementations"]:
        snapshot = folder / "source" / file
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if snapshot.exists() and snapshot.read_bytes() != Path(file).read_bytes():
            raise ValueError("Immutable implementation snapshot changed")
        snapshot.write_bytes(Path(file).read_bytes())
    work = []
    for item in cohort:
        paper = papers[item["paper_id"]]
        if paper["split"] != "development":
            raise ValueError("Table repair tuning cannot access evaluation sources")
        source = table_source(Path(extractions[paper["paper_id"]]["output"]) / "document.json", item["index"])
        for path in item["packs"]:
            pack = read(path)
            region = next(r for r in source["regions"] if r["page"] == pack["page"])
            current = extract_region_tokens(paper["pdf_path"], region, expected_sha256=paper["sha256"])
            if current != pack:
                raise ValueError("PDF word extraction changed; rebuild and preserve the old generation")
            work.append((item, source, pack))

    def process(entry):
        item, source, pack = entry
        target = folder / f"{digest([source['sha256'], pack['sha256']])}.json"
        if target.exists():
            return read(target)
        provider = Voyager(timeout=180)
        result = {"paper_id": item["paper_id"], "table_index": item["index"], "page": pack["page"]}
        try:
            result.update(status="complete", **propose_table(pack, source, provider, model=args.model))
        except (ValueError, RuntimeError, httpx.HTTPError) as error:
            result.update(
                status="failed",
                error_type=type(error).__name__,
                qualification="Failure preserved; no fabricated replacement records.",
            )
        finally:
            provider.close()
        atomic_json(target, result)
        return result

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process, entry) for entry in work]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            checks = result.get("reconstruction", {})
            print(
                json.dumps(
                    {
                        "done": len(results),
                        "total": len(work),
                        "paper": result["paper_id"],
                        "status": result["status"],
                        "accepted": len(checks.get("accepted", [])),
                        "rejected": len(checks.get("rejected", [])),
                    }
                ),
                flush=True,
            )
    report = {
        "configuration": configuration,
        "status": "complete_with_failures" if any(r["status"] != "complete" for r in results) else "complete",
        "results": sorted(results, key=lambda r: (r["paper_id"], r["table_index"], r["page"])),
        "qualification": "Development repair candidates with model-proposed roles. No questions, scoring registry or reference answers were read. Not independent accuracy labels; automatic corpus and published query indexes unchanged.",
    }
    run_id = digest([configuration, [(s["sha256"], p["sha256"]) for _, s, p in work]])[:16]
    atomic_json(folder / f"run-{run_id}.json", report)
    atomic_json(f"docs/results/pdf-table-layout-development-{run_id}-v1.json", report)
    atomic_json("artifacts/pdf-table-layout-development.json", report)
    print(json.dumps({"status": report["status"], "run_id": run_id}), flush=True)


if __name__ == "__main__":
    main()
