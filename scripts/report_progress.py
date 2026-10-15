"""Compact credential-free durable summary from real experiment artifacts."""

import hashlib
import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def main():
    numerical = read("artifacts/planner/results.json")
    hybrid = read("artifacts/hybrid-benchmark.json")
    vector = read("artifacts/vector-benchmark.json")
    chart = read("artifacts/chart-experiment.json")
    corpus = read("data/corpus/manifest.json")
    extraction = read("artifacts/extraction-corpus.json")
    automatic = read("artifacts/automatic-pilot.json")
    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "goal_status": "active, project incomplete",
        "versions": {
            p: importlib.metadata.version(p)
            for p in ("docling", "pymupdf", "faiss-cpu", "rocksdict", "numpy", "torch", "transformers")
        },
        "numerical": {
            "queries": numerical["queries_checked"],
            "totals": numerical["totals"],
            "planning_total_ms": sum(r["planning_median_ms"] for r in numerical["results"]),
            "qualification": numerical["qualification"],
            "cache_regime": numerical["cache_regime"],
        },
        "hybrid": {
            "queries": len(hybrid["results"]),
            "choices": hybrid["choices"],
            "qualification": hybrid["qualification"],
        },
        "vector": {
            "queries": len(vector["results"]),
            "qualification": vector["qualification"],
            "mean_recall": {
                p: sum(r["answers"][p]["recall_at_5"] for r in vector["results"]) / len(vector["results"])
                for p in ("P07-4", "P07-32", "P08-4", "P08-32")
            },
        },
        "chartqa": {
            "questions": 6,
            "correct": {
                p: sum(r["methods"][p].get("relaxed_match", False) for r in chart["results"][:6])
                for p in ("deplot", "qwen3-vl-32b", "gemma4-31b-it")
            },
            "qualification": chart["qualification"],
        },
        "automatic_subset": {k: automatic[k] for k in ("observations", "reporting_groups", "qualification")},
        "corpus": {
            "downloaded": len(corpus["papers"]),
            "hashes_verified": all(
                hashlib.sha256(Path(p["pdf_path"]).read_bytes()).hexdigest() == p["sha256"]
                for p in corpus["papers"]
            ),
            "extracted_complete_snapshot": sum(r["status"] == "complete" for r in extraction),
            "extracted_failed_snapshot": sum(r["status"] == "failed" for r in extraction),
            "selection": corpus["selection"],
        },
    }
    out = Path("docs/results")
    out.mkdir(exist_ok=True)
    (out / "development-checkpoint.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["corpus"], indent=2))


if __name__ == "__main__":
    main()
