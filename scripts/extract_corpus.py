"""Restartable Docling conversion of the pinned corpus, one paper at a time."""

import json
from pathlib import Path

from evidence_planner.ingestion import extract


def main():
    manifest = json.loads(Path("data/corpus/manifest.json").read_text())
    results = []
    for paper in manifest["papers"]:
        print(f"Extracting {paper['paper_id']} ({len(results) + 1}/{len(manifest['papers'])})", flush=True)
        try:
            result = dict(extract(paper["pdf_path"]), paper_id=paper["paper_id"], split=paper["split"])
        except Exception as e:
            # A single malformed document must not abort the rest of a resumable batch.
            result = {
                "status": "failed",
                "paper_id": paper["paper_id"],
                "error_type": type(e).__name__,
                "error": str(e),
            }
        results.append(result)
        target = Path("artifacts/extraction-corpus.json")
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(results, indent=2) + "\n")
        temp.replace(target)
        print(
            json.dumps(
                {
                    "paper_id": paper["paper_id"],
                    "status": result["status"],
                    "tables": result.get("tables"),
                    "numeric_candidates": result.get("numeric_candidates"),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
