import json
from pathlib import Path

from evidence_planner.ingestion import extract

if __name__ == "__main__":
    manifest = json.loads(Path("data/pilot/paper-manifest.json").read_text())
    results = []
    for paper in manifest["papers"]:
        print(f"Extracting {paper['slug']} with Docling", flush=True)
        try:
            result = extract(paper["pdf_path"])
        except Exception as e:
            result = {
                "status": "failed",
                "paper_id": paper["paper_id"],
                "error_type": type(e).__name__,
                "error": str(e),
            }
        results.append(result)
        Path("artifacts").mkdir(exist_ok=True)
        Path("artifacts/extraction-pilot.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(result), flush=True)
