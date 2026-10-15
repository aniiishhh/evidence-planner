"""Embed actual Docling text chunks, separately from the manual planning fixture."""

import hashlib
import json
from pathlib import Path

import numpy as np

from evidence_planner.provider import Voyager
from evidence_planner.vectors import VectorStore


def main():
    manifests = json.loads(Path("artifacts/extraction-pilot.json").read_text())
    records = []
    for m in manifests:
        if m["status"] != "complete":
            continue
        path = Path(m["output"])
        raw = json.loads((path / "document.json").read_text())
        for i, t in enumerate(raw["texts"]):
            text = t.get("text", "").strip()
            if len(text) < 60 or t.get("label") in ("page_header", "page_footer", "reference"):
                continue
            # Short overlapping chunks retain source paragraph provenance.
            for offset in range(0, len(text), 1100):
                part = text[max(0, offset - 100) : offset + 1100]
                records.append(
                    {
                        "id": f"{path.parent.name}-text{i}-{offset}",
                        "paper_id": path.parent.name,
                        "content": part,
                        "representation": "docling_extracted_text",
                        "source_sha256": m["config"]["sha256"],
                        "extraction_run": m["runid"],
                        "provenance": t.get("prov", []),
                        "label": t.get("label"),
                    }
                )
    generation = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()[:16]
    target = Path(f"data/indexes/pilot-text-{generation}")
    if not target.exists():
        api = Voyager(timeout=120)
        vectors = []
        try:
            for offset in range(0, len(records), 24):
                batch, result = api.embed([r["content"] for r in records[offset : offset + 24]])
                vectors.append(batch)
                print(
                    json.dumps(
                        {
                            "embedded": min(offset + 24, len(records)),
                            "total": len(records),
                            "request_ms": result["elapsed_ms"],
                            "replayed": result["replayed"],
                        }
                    ),
                    flush=True,
                )
            VectorStore.build(
                target,
                records,
                np.concatenate(vectors),
                model="qwen3-embedding-4b",
                source_generation=generation,
            )
        finally:
            api.close()
    store = VectorStore(target)
    question = "Which browser agents use a hierarchical planner to delegate subtasks to an executor?"
    api = Voyager()
    query, _ = api.embed([question])
    api.close()
    answers = {}
    for plan in ("P05", "P06"):
        answers[plan] = store.search(query[0], k=5, plan=plan)
    assert [h["id"] for h in answers["P05"]["hits"]] == [h["id"] for h in answers["P06"]["hits"]]
    report = {
        "index": str(target),
        "manifest": store.manifest,
        "question": question,
        "answers": answers,
        "hit_evidence": [store.records[store.positions[h["id"]]] for h in answers["P05"]["hits"]],
        "qualification": "Genuinely embedded automatic paper text; relevance is not independently labeled.",
    }
    Path("artifacts/semantic-pilot.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"index": str(target), "chunks": len(records), "exact_paths_agree": True}), flush=True)


if __name__ == "__main__":
    main()
