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
        assert not result["complete"]
        assert all(h["id"] in eligible for h in result["hits"])
        recall = len({h["id"] for h in result["hits"]} & truth) / 10
        assert recall >= 0.8


def test_bad_vector_generation(tmp_path):
    with pytest.raises(ValueError):
        VectorStore.build(tmp_path / "bad", [{"id": "a"}], [[0, 0]], model="test", source_generation="t")
    with pytest.raises(ValueError):
        normalize([[float("nan"), 1]])
