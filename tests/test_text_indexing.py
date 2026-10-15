import json
import shutil

import numpy as np
import pytest

from evidence_planner.text_indexing import build_text_index
from evidence_planner.vectors import VectorStore


def test_resumes_batches_and_refuses_corrupt_vectors(tmp_path):
    calls = []

    class FakeProvider:
        def __init__(self, **kwargs):
            pass

        def close(self):
            pass

        def embed(self, texts, model):
            calls.append(list(texts))
            matrix = np.asarray([[len(t), ord(t[0]), 1] for t in texts], dtype="float32")
            return matrix, {"elapsed_ms": 1.25, "replayed": False}

    records = [{"id": str(i), "content": "word" + str(i)} for i in range(7)]
    result = build_text_index(records, root=tmp_path, batch_size=3, provider_factory=FakeProvider)
    assert len(calls) == 3
    assert len(VectorStore(result["index"]).ids) == 7
    shutil.rmtree(result["index"])  # Simulate losing only the final index, retain successful batches.
    resumed = build_text_index(records, root=tmp_path, batch_size=3, provider_factory=FakeProvider)
    assert len(calls) == 3
    assert resumed["embedding_stage"]["stage_hits"] == 3
    shutil.rmtree(resumed["index"])
    batch = next((tmp_path / "cache/embedding-stages").glob("*/*.npy"))
    if batch.name == "assembled.npy":
        batch = next(p for p in batch.parent.glob("*.npy") if p.name != "assembled.npy")
    np.save(batch, np.zeros((3, 3), dtype="float32"))
    with pytest.raises(ValueError, match="Corrupt"):
        build_text_index(records, root=tmp_path, batch_size=3, provider_factory=FakeProvider)
    status = json.loads(next((tmp_path / "cache/embedding-stages").glob("*/progress.json")).read_text())
    assert status["status"] == "failed"


def test_identical_batches_share_one_request(tmp_path):
    calls = []

    class FakeProvider:
        def __init__(self, **kwargs):
            pass

        def close(self):
            pass

        def embed(self, texts, model):
            calls.append(texts)
            return np.ones((len(texts), 3), dtype="float32"), {"elapsed_ms": 1, "replayed": False}

    records = [{"id": str(i), "content": "same paragraph"} for i in range(6)]
    result = build_text_index(records, root=tmp_path, batch_size=3, workers=2, provider_factory=FakeProvider)
    assert len(calls) == 1
    assert result["embedding_stage"]["stage_hits"] == 1
    assert len(VectorStore(result["index"]).ids) == 6
