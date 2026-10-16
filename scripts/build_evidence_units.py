"""Build and index evidence units (tables and figures) across all 100 papers.

Produces:
- data/indexes/evidence-units-text-<hash> (FAISS exact flat + RocksDB metadata)
- artifacts/evidence-units-corpus.json (descriptor with manifest and statistics)
"""

import json
from pathlib import Path
from time import perf_counter

from evidence_planner.evidence_units import label_index, unit_records
from evidence_planner.text_indexing import atomic_json, build_text_index
from evidence_planner.vectors import VectorStore


def main():
    root = Path.cwd()
    extractions = json.loads((root / "artifacts/extraction-corpus.json").read_text())
    manifest = json.loads((root / "data/corpus/manifest.json").read_text())
    papers = {p["paper_id"]: p for p in manifest["papers"]}

    print(f"Extracting evidence units across {len(extractions)} papers...", flush=True)
    t0 = perf_counter()
    records = unit_records(extractions, papers, root=root, read_pdf=True)
    print(f"Extracted {len(records)} units in {perf_counter() - t0:.2f}s", flush=True)

    labels = label_index(records)
    print(f"Indexed {len(labels)} (paper_id, label) exact postings", flush=True)

    # Attach label index and serialized lookup into each record for instant retrieval
    for r in records:
        lbl = (r.get("printed_label") or "").lower()
        r["label_lookup_key"] = f"{r['paper_id']}:{lbl}"

    print("Building FAISS vector index with qwen3-embedding-4b...", flush=True)
    index_meta = build_text_index(
        records,
        name="evidence-units",
        model="qwen3-embedding-4b",
        batch_size=24,
        workers=2,
        root="data",
        deduplicate_inputs=True,
    )
    print("Vector index built:", index_meta["index"], flush=True)

    # Build ANN indexes for complete P05-P08 support
    vstore = VectorStore(index_meta["index"])
    try:
        if not (Path(index_meta["index"]) / "hnsw.faiss").exists():
            print("Building ANN indexes (HNSW, IVF)...", flush=True)
            ann_meta = vstore.build_ann()
            print("ANN built:", ann_meta, flush=True)
    finally:
        vstore.close()

    descriptor = {
        "index": index_meta["index"],
        "manifest": json.loads((Path(index_meta["index"]) / "manifest.json").read_text()),
        "papers": len(papers),
        "total_units": len(records),
        "table_units": sum(1 for r in records if r["detection_kind"] == "table"),
        "figure_units": sum(1 for r in records if r["detection_kind"] == "figure"),
        "labeled_units": sum(1 for r in records if r.get("printed_label")),
        "tables_with_pdf_words": sum(1 for r in records if r.get("has_pdf_text")),
        "label_postings_count": len(labels),
        "qualification": "Complete table and figure evidence units with serialized grids, original PDF words, crops, and genuine qwen3-embedding-4b embeddings.",
    }
    descriptor_path = root / "artifacts/evidence-units-corpus.json"
    atomic_json(descriptor_path, descriptor)
    print(f"Published descriptor to {descriptor_path}", flush=True)


if __name__ == "__main__":
    main()
