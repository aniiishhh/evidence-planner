import json

import numpy as np

from evidence_planner.evidence_retrieval import EvidenceRetriever, calibrate, model_path
from evidence_planner.vectors import VectorStore


def test_exact_cost_routes_agree_with_independent_scores_and_bind_generation(tmp_path):
    matrix = np.random.default_rng(15).normal(size=(96, 16)).astype("float32")
    path = tmp_path / "index"
    VectorStore.build(
        path,
        [{"id": f"u{i:03}", "paper_id": str(i % 4)} for i in range(96)],
        matrix,
        model="fixture",
        source_generation="test",
    )
    store = VectorStore(path)
    try:
        store.build_ann()
        report = calibrate(store, repeats=1)
        assert not set(report["calibration_positions"]) & set(report["validation_positions"])
        assert all(c["same_neighbors"] for c in report["validation"])
        output = model_path(tmp_path, store)
        output.parent.mkdir(parents=True)
        output.write_text(json.dumps(report))
        retriever = EvidenceRetriever(store, tmp_path)
        q = store.vectors[17]
        hits, traces = retriever.search(q, {"1", "2"}, 7, collection="test")
        normalized_q = q.copy() / np.linalg.norm(q)
        scores = np.einsum("ij,j->i", store.vectors, normalized_q, dtype=np.float64, optimize=False)
        eligible = [i for i, r in enumerate(store.records) if r["paper_id"] in {"1", "2"}]
        expected = sorted(eligible, key=lambda i: (-scores[i], store.ids[i]))[:7]
        assert [h["id"] for h in hits] == [store.ids[i] for i in expected]
        assert len(traces) == 2
        assert all({c["plan"] for c in t["candidates"]} == {"P05", "P06", "P08"} for t in traces)
        assert all(c["exact"] for t in traces for c in t["candidates"])
        assert all(
            t["selected"] == min(t["candidates"], key=lambda c: c["estimated_ms"])["plan"] for t in traces
        )
    finally:
        store.close()
