"""Build hash-bound PDF words for a source-only, development table cohort."""

import argparse
import hashlib
import json
from pathlib import Path

from evidence_planner.pdf_tokens import TOKEN_PROTOCOL, extract_region_tokens, grounded_number
from evidence_planner.text_indexing import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper", action="append", default=[])
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()
    # Source locators are an explicit cohort, never QA questions or answers.
    cohort = json.loads(Path("data/benchmarks/pdf-table-development-v1.json").read_text())
    papers = {p["paper_id"]: p for p in json.loads(Path("data/corpus/manifest.json").read_text())["papers"]}
    extractions = {r["paper_id"]: r for r in json.loads(Path("artifacts/extraction-corpus.json").read_text())}
    selected = [r for r in cohort["tables"] if not args.paper or r["paper_id"] in args.paper][: args.limit]
    if args.limit < 1 or not selected:
        raise ValueError("Select at least one development table")
    results = []
    for item in selected:
        paper = papers[item["paper_id"]]
        if paper["split"] != "development":
            raise ValueError("Source repair is restricted to development papers")
        extraction = extractions[paper["paper_id"]]
        regions = json.loads((Path(extraction["output"]) / "regions.json").read_text())
        matches = [r for r in regions if r["kind"] == "table" and r["index"] == item["index"]]
        packs = [
            extract_region_tokens(paper["pdf_path"], r, expected_sha256=paper["sha256"]) for r in matches
        ]
        if not packs:
            raise ValueError("No source regions found")
        paths, counts = [], []
        for pack in packs:
            path = Path("data/extracted/pdf-words") / f"{pack['sha256']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and json.loads(path.read_text()) != pack:
                raise ValueError("Immutable token pack changed")
            atomic_json(path, pack)
            numbers = []
            for token in pack["tokens"]:
                try:
                    numbers.append(grounded_number(pack, token["id"]))
                except ValueError:
                    continue
            paths.append(str(path))
            counts.append(
                {
                    "page": pack["page"],
                    "words": len(pack["tokens"]),
                    "numeric_words": len(numbers),
                    "boundary_overlaps": len(pack["boundary_overlaps"]),
                }
            )
        result = {**item, "packs": paths, "counts": counts}
        results.append(result)
        print(json.dumps(result), flush=True)
    report = {
        "protocol": TOKEN_PROTOCOL,
        "implementation_sha256": hashlib.sha256(
            Path("src/evidence_planner/pdf_tokens.py").read_bytes()
        ).hexdigest(),
        "cohort_sha256": hashlib.sha256(
            Path("data/benchmarks/pdf-table-development-v1.json").read_bytes()
        ).hexdigest(),
        "results": results,
        "qualification": "Development-only source grounding readiness, not measurement association accuracy. Original automatic corpus remains unchanged.",
    }
    atomic_json("artifacts/pdf-table-grounding-development.json", report)
    atomic_json("docs/results/pdf-table-grounding-development-v1.json", report)


if __name__ == "__main__":
    main()
