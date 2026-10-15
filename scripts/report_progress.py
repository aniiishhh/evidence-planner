"""Compact credential-free durable summary from real experiment artifacts."""

import hashlib
import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def vector_summary(vector):
    keys = sorted({p for r in vector["results"] for p in r["answers"] if p.startswith(("P07", "P08"))})
    return {
        "queries": len(vector["results"]),
        "index_manifest": vector["index_manifest"],
        "qualification": vector["qualification"],
        "ann_calibration_cases": len(vector.get("ann_calibration", [])),
        "ann_training_source": "separate_ann_calibration"
        if "ann_calibration" in vector
        else "legacy_in_sample_development_results",
        "ann_query_split_disjoint": not bool(
            {r.get("query_position") for r in vector.get("ann_calibration", [])}
            & {r.get("query_position") for r in vector["results"]}
        )
        if "ann_calibration" in vector
        else None,
        "mean_recall": {
            p: sum(r["answers"][p]["recall_at_5"] for r in vector["results"]) / len(vector["results"])
            for p in keys
        },
        "minimum_recall": {p: min(r["answers"][p]["recall_at_5"] for r in vector["results"]) for p in keys},
        "exact_selector_choices": {
            p: sum(r["selected"] == p for r in vector["results"]) for p in ("P05", "P06")
        },
    }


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
        "vector": vector_summary(vector),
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
            "raw_counts": {
                field: sum(r.get(field, 0) for r in extraction if r["status"] == "complete")
                for field in ("tables", "pictures", "texts", "numeric_candidates", "crops")
            },
            "selection": corpus["selection"],
        },
    }
    if Path("artifacts/vector-corpus-benchmark.json").exists():
        report["vector_corpus"] = vector_summary(read("artifacts/vector-corpus-benchmark.json"))
    if Path("artifacts/semantic-corpus.json").exists():
        report["corpus_text_index"] = read("artifacts/semantic-corpus.json")
    out = Path("docs/results")
    out.mkdir(exist_ok=True)
    (out / "development-checkpoint.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["corpus"], indent=2))


if __name__ == "__main__":
    main()
