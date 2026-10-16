import json

import numpy as np
import pytest

from evidence_planner.vectors import VectorStore, normalize


def test_exact_filtered_paths_ties_and_reload(tmp_path):
    rng = np.random.default_rng(510)
    vectors = normalize(rng.normal(size=(250, 32)))
    vectors[:4] = vectors[0]  # Deliberate equal-score boundary across filters.
    ids = [f"chunk-{i:04}" for i in range(len(vectors))]
    records = [{"id": oid} for oid in ids]
    path = tmp_path / "vec"
    VectorStore.build(path, records, vectors, model="test-generated", source_generation="test")
    store = VectorStore(path)
    for query in (vectors[0], vectors[-1], normalize(rng.normal(size=(1, 32)))[0]):
        for eligible in (ids, ids[1:3], ids[::3], []):
            for k in (1, 7, 300):
                subset = store.search(query, eligible=eligible, k=k, plan="P05")
                global_first = store.search(query, eligible=eligible, k=k, plan="P06")
                assert [h["id"] for h in subset["hits"]] == [h["id"] for h in global_first["hits"]]
                # NumPy reference allowed float32 differences; independently verify score/eligibility.
                scores = np.asarray(store.vectors) @ normalize(query.reshape(1, -1))[0]
                wanted = sorted(
                    (i for i, oid in enumerate(ids) if oid in eligible), key=lambda i: (-scores[i], ids[i])
                )[:k]
                assert [h["id"] for h in subset["hits"]] == [ids[i] for i in wanted]
    assert store.search(vectors[0], eligible=ids[1:3], k=1, plan="P06")["work"]["vector_comparisons"] >= len(
        ids
    )
    with pytest.raises(ValueError, match="ANN"):
        store.search(vectors[0], plan="P07", mode="exact")
    with pytest.raises(ValueError, match="not in"):
        store.search(vectors[0], eligible=["missing"])
    with pytest.raises(ValueError, match="dimension"):
        store.search(np.ones(5))


def test_ann_contract_and_recall(tmp_path):
    rng = np.random.default_rng(17)
    matrix = rng.normal(size=(320, 24))
    matrix[:6] = matrix[0]
    path = tmp_path / "vec"
    VectorStore.build(
        path, [{"id": str(i)} for i in range(320)], matrix, model="test", source_generation="test"
    )
    store = VectorStore(path)
    store.build_ann()
    eligible = [str(i) for i in range(0, 320, 2)]
    exact = store.search(matrix[0], eligible=eligible, k=10)
    truth = {h["id"] for h in exact["hits"]}
    for plan in ("P07", "P08"):
        result = store.search(matrix[0], eligible=eligible, k=10, plan=plan, mode="approximate", nprobe=64)
        assert result["complete"] == (plan == "P08")
        assert all(h["id"] in eligible for h in result["hits"])
        recall = len({h["id"] for h in result["hits"]} & truth) / 10
        assert recall >= 0.8
    with pytest.raises(ValueError, match="every inverted list"):
        store.search(matrix[0], eligible=eligible, plan="P08", mode="exact", nprobe=1)
    exhaustive = store.search(
        matrix[0], eligible=eligible, k=1, plan="P08", mode="exact", nprobe=store.ivf.nlist
    )
    assert exhaustive["complete"]
    assert exhaustive["hits"][0]["id"] == "0"
    assert "max_codes=0" in exhaustive["exactness_certificate"]


def test_bad_vector_generation(tmp_path):
    with pytest.raises(ValueError):
        VectorStore.build(tmp_path / "bad", [{"id": "a"}], [[0, 0]], model="test", source_generation="t")
    with pytest.raises(ValueError):
        normalize([[float("nan"), 1]])


def test_high_dimension_duplicate_ties_use_same_scoring_across_faiss_kernels(tmp_path):
    rng = np.random.default_rng(20261)
    matrix = rng.normal(size=(320, 2560))
    matrix[:270] = matrix[0]
    records = [{"id": f"row-{i:04}", "paper_id": "p", "label": "text"} for i in range(len(matrix))]
    path = tmp_path / "canonical"
    VectorStore.build(path, records, matrix, model="test", source_generation="canonical")
    store = VectorStore(path)
    try:
        store.build_ann()
        for vector in (matrix[0], matrix[0] + rng.normal(size=2560) * 0.4):
            answers = [
                store.search(vector, filters={"label": "text"}, k=5, plan=p, nprobe=store.ivf.nlist)
                for p in ("P05", "P06", "P08")
            ]
            assert all(a["hits"] == answers[0]["hits"] for a in answers)
            assert [h["id"] for h in answers[0]["hits"]] == [f"row-{i:04}" for i in range(5)]
            assert answers[0]["canonical_score_rows"] >= 270
            assert answers[0]["float32_boundary_roundoff_guard"] > 0
            json.dumps(answers)
    finally:
        store.close()


def test_metadata_posting_vs_actual_vector_first_filter_order(tmp_path):
    rng = np.random.default_rng(41)
    matrix = rng.normal(size=(140, 16))
    records = [
        {"id": str(i), "paper_id": str(i % 3), "label": "text" if i % 2 else "caption"} for i in range(140)
    ]
    path = tmp_path / "meta"
    VectorStore.build(path, records, matrix, model="test", source_generation="meta")
    store = VectorStore(path)
    second_reader = VectorStore(path)  # Immutable RocksDB metadata permits concurrent read-only handles.
    try:
        for filters in ({"paper_id": "1"}, {"paper_id": "2", "label": "text"}, {"paper_id": "absent"}):
            subset = store.search(matrix[0], filters=filters, k=5, plan="P05")
            global_first = store.search(matrix[0], filters=filters, k=5, plan="P06")
            assert subset["hits"] == global_first["hits"]
            assert global_first["work"]["postings"] == 0
            assert all(all(store.record(h["id"])[k] == v for k, v in filters.items()) for h in subset["hits"])
        assert store.search(matrix[0], filters={"paper_id": "1"}, plan="P05")["work"]["postings"] > 0
        with pytest.raises(ValueError):
            store.search(matrix[0], filters={"paper_id": None}, plan="P06")
    finally:
        second_reader.close()
        store.close()
