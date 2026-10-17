"""Calibrate three exact paths and check disjoint probes, without model calls."""

import json
from collections import Counter
from pathlib import Path

from evidence_planner.evidence_retrieval import calibrate, model_path
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vectors import VectorStore


def main():
    for descriptor in ("semantic-corpus", "evidence-units-corpus"):
        index = json.loads(Path(f"artifacts/{descriptor}.json").read_text())["index"]
        store = VectorStore(index)
        try:
            path = model_path(Path.cwd(), store)
            if path.exists():
                raise FileExistsError(f"Calibration is immutable: {path}")
            report = calibrate(store)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(path, report)
            print(
                json.dumps(
                    {
                        "collection": descriptor,
                        "model": str(path),
                        "validation_choices": dict(Counter(r["selected"] for r in report["validation"])),
                        "exact_agreement": all(r["same_neighbors"] for r in report["validation"]),
                    }
                ),
                flush=True,
            )
        finally:
            store.close()


if __name__ == "__main__":
    main()
