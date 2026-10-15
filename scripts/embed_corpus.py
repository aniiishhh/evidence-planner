"""Index every available paper's actual text with bounded resumable API batches."""

import json
from pathlib import Path

from evidence_planner.text_indexing import atomic_json, build_text_index, text_records


def main():
    manifests = json.loads(Path("artifacts/extraction-corpus.json").read_text())
    records = text_records(manifests)
    print(json.dumps({"papers": len(manifests), "chunks": len(records)}), flush=True)
    report = build_text_index(records, progress="artifacts/corpus-embedding-progress.json")
    report["papers"] = len(manifests)
    report["qualification"] = (
        "Actual automatically extracted text; index exactness is not independent relevance or source accuracy."
    )
    atomic_json("artifacts/semantic-corpus.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
