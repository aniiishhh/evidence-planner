"""Embed exact unique mock descriptions, retaining configuration-level identities."""

import argparse
import hashlib
import json
from pathlib import Path

from evidence_planner.datasets import load_dataset
from evidence_planner.provider import Voyager
from evidence_planner.realistic import description_records
from evidence_planner.text_indexing import atomic_json, build_text_index
from evidence_planner.vectors import VectorStore

PROBES = [
    ("hierarchical", "Find agents that delegate subtasks from a high-level planner to an action executor."),
    ("hierarchical", "Which approaches separate task decomposition from low-level browser actions?"),
    ("text", "Find controllers that read DOM or accessibility text without receiving screenshots."),
    ("text", "Which methods operate from text observations and no rendered page images?"),
    ("episodic", "Find agents that retrieve traces remembered from earlier, separate tasks."),
    ("episodic", "Which methods keep an episodic store across tasks?"),
    ("retrieval", "Find agents that look up reusable browser routines in a skill library."),
    ("retrieval", "Which methods retrieve existing browser skills before acting?"),
    ("unknown", "Find descriptions where it is unknown whether a separate task planner is used."),
    ("unknown", "Which reports leave the organization of planning and execution unspecified?"),
]


def diagnostic(vectors, entities, records):
    configs = {c["id"]: c for c in entities["method_configuration"]}

    def relevant(oid, label):
        c = configs[oid]
        return {
            "hierarchical": c["semantic_truth"]["hierarchical"] is True,
            "unknown": c["semantic_truth"]["hierarchical"] is None,
            "text": c.get("actual_modality", c.get("modality")) == "text",
            "episodic": c.get("settings", {}).get("memory") == "episodic",
            "retrieval": c.get("settings", {}).get("tools") == "retrieval",
        }[label]

    provider = Voyager(timeout=120)
    try:
        matrix, response = provider.embed(
            [question for _, question in PROBES], model=vectors.manifest["model"]
        )
    finally:
        provider.close()
    reports = []
    for i, (label, question) in enumerate(PROBES):
        exact = vectors.search(matrix[i], filters={}, k=5, plan="P05")
        alternative = vectors.search(matrix[i], filters={}, k=5, plan="P06")
        assert [h["id"] for h in exact["hits"]] == [h["id"] for h in alternative["hits"]]
        truth = [relevant(h["id"], label) for h in exact["hits"]]
        reports.append(
            {
                "question": question,
                "relevance_label": label,
                "precision_at_5": sum(truth) / len(truth),
                "matches_generator_truth": truth,
                "exact": exact,
                "other": alternative,
                "unique_returned_descriptions": len({configs[h["id"]]["description"] for h in exact["hits"]}),
            }
        )
    return {
        "queries": reports,
        "query_embedding": {k: v for k, v in response.items() if k in ["elapsed_ms", "replayed", "request"]},
        "qualification": "Ten development probes against declared fictional behavior labels. Generated prose and repeated exact-text configurations are not independent real-source relevance judgments. No corpus-vector self queries or fabricated vectors.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=911)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    generation = json.loads(Path(f"artifacts/realistic-mock-{args.seed}.json").read_text())
    rows, entities = load_dataset(generation["dataset"])
    records = description_records(entities)
    print(
        json.dumps(
            {
                "observations": len(rows),
                "configuration_vectors": len(records),
                "unique_inputs": len({r["content"] for r in records}),
            }
        ),
        flush=True,
    )
    report = build_text_index(
        records,
        name=f"source-shaped-{args.seed}",
        deduplicate_inputs=True,
        progress=f"artifacts/mock-embedding-progress-{args.seed}.json",
    )
    vectors = VectorStore(report["index"])
    try:
        report["ann"] = (
            vectors.build_ann() if not (vectors.path / "hnsw.faiss").exists() else {"resumed_complete": True}
        )
        report["numeric_index"] = generation["index"]
        report["dataset"] = generation["dataset"]
        report["dataset_sha256"] = hashlib.sha256(Path(generation["dataset"]).read_bytes()).hexdigest()
        report["unique_inputs"] = len({r["content"] for r in records})
        report["representation"] = (
            "genuine Voyager embeddings, reused exactly for identical description text; no perturbations or simulated vectors"
        )
        report["configuration_count"] = len(records)
        if args.diagnostic:
            report["diagnostic"] = diagnostic(vectors, entities, records)
    finally:
        vectors.close()
    atomic_json(f"artifacts/semantic-mock-{args.seed}.json", report)
    print(
        json.dumps({k: v for k, v in report.items() if k not in ["diagnostic", "embedding_stage"]}),
        flush=True,
    )


if __name__ == "__main__":
    main()
