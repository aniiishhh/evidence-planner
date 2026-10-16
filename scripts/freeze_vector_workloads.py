"""Bind authored query text and metadata-only filters before vector cost fitting."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evidence_planner.provider import Voyager
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/evaluation/vector-v1")
PROTOCOL = Path("docs/evaluation/vector-protocol-v1.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Frozen binding differs at {path}")
    else:
        atomic_json(path, value)


def filters(records, role):
    counts = {f: Counter(r.get(f) for r in records if r.get(f) is not None) for f in ("paper_id", "label")}
    papers = sorted(counts["paper_id"], key=lambda p: (counts["paper_id"][p], p))
    labels = sorted(counts["label"], key=lambda p: (counts["label"][p], p))

    def paper(q):
        return papers[round(q * (len(papers) - 1))]

    if role == "calibration":
        return [
            ("all", {}),
            ("most_common_label", {"label": labels[-1]}),
            ("least_common_label", {"label": labels[0]}),
            *[(f"paper_quantile_{q}", {"paper_id": paper(q)}) for q in (0, 0.5, 1)],
        ]
    return [
        ("all", {}),
        ("middle_label", {"label": labels[len(labels) // 2]}),
        *[(f"paper_quantile_{q}", {"paper_id": paper(q)}) for q in (0.2, 0.8)],
        ("largest_paper_and_common_label", {"paper_id": papers[-1], "label": labels[-1]}),
        ("absent_label", {"label": "absent-vector-v1-label"}),
    ]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text())
    texts = protocol["calibration_questions"] + protocol["evaluation_questions"]
    if len(set(texts)) != len(texts):
        raise ValueError("Query identities must be disjoint")
    frozen = {"protocol_sha256": sha(PROTOCOL), "tracks": {}}
    for track, descriptor in protocol["tracks"].items():
        report = json.loads(Path(descriptor).read_text())
        path = Path(report["index"])
        records = json.loads((path / "records.json").read_text())
        requests = []
        for role in ("calibration", "evaluation"):
            for i, text in enumerate(protocol[f"{role}_questions"]):
                for template, restriction in filters(records, role):
                    actual = sum(all(r.get(f) == v for f, v in restriction.items()) for r in records)
                    for k in protocol[f"{role}_k"]:
                        requests.append(
                            {
                                "id": f"{role}-{i}-{template}-k{k}",
                                "query_id": f"{role}-{i}",
                                "text": text,
                                "vector_position": i
                                + (0 if role == "calibration" else len(protocol["calibration_questions"])),
                                "role": role,
                                "template": template,
                                "filters": restriction,
                                "eligible": actual,
                                "k": k,
                            }
                        )
        frozen["tracks"][track] = {
            "index": str(path),
            "descriptor": descriptor,
            "descriptor_sha256": sha(descriptor),
            "manifest": report["manifest"],
            "index_files_sha256": {
                name: sha(path / name)
                for name in (
                    "manifest.json",
                    "records.json",
                    "vectors.npy",
                    "flat.faiss",
                    "hnsw.faiss",
                    "ivf.faiss",
                )
            },
            "index_files_bytes": {p.name: p.stat().st_size for p in path.iterdir() if p.is_file()},
            "requests": requests,
        }
    immutable(ROOT / "workloads.json", frozen)
    immutable("docs/evaluation/vector-workloads-v1.json", frozen)
    embedding_path = ROOT / "query-embeddings.npy"
    if not embedding_path.exists():
        provider = Voyager(timeout=120)
        try:
            matrix, response = provider.embed(texts, model=protocol["model"])
        finally:
            provider.close()
        with embedding_path.with_suffix(".tmp").open("wb") as out:
            np.save(out, matrix, allow_pickle=False)
        embedding_path.with_suffix(".tmp").replace(embedding_path)
        atomic_json(
            ROOT / "query-embeddings.json",
            {
                "protocol_sha256": sha(PROTOCOL),
                "text_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
                "file_sha256": sha(embedding_path),
                "shape": list(matrix.shape),
                "model": protocol["model"],
                "provider_replayed": response["replayed"],
                "original_request_ms": response["elapsed_ms"],
            },
        )
    print(
        json.dumps(
            {
                "tracks": len(frozen["tracks"]),
                "questions": len(texts),
                "requests": {t: len(r["requests"]) for t, r in frozen["tracks"].items()},
            }
        )
    )


if __name__ == "__main__":
    main()
