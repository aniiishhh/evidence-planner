"""FAISS exact/ANN access paths with stable IDs and explicit quality contracts."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from .models import Work

faiss.omp_set_num_threads(4)


def normalize(matrix):
    matrix = np.ascontiguousarray(matrix, dtype="float32").copy()
    if matrix.ndim != 2 or not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
        raise ValueError("Expected finite nonzero vectors in a 2D matrix")
    faiss.normalize_L2(matrix)
    return matrix


class VectorStore:
    def __init__(self, path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        if self.manifest["status"] != "complete":
            raise ValueError("Vector generation is incomplete")
        self.records = json.loads((self.path / "records.json").read_text())
        self.ids = [r["id"] for r in self.records]
        self.positions = {oid: i for i, oid in enumerate(self.ids)}
        self.vectors = np.load(self.path / "vectors.npy", mmap_mode="r")
        self.flat = faiss.read_index(str(self.path / "flat.faiss"))
        self.hnsw = None
        self.ivf = None

    @classmethod
    def build(cls, path, records, vectors, *, model, source_generation):
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"Immutable vector generation exists: {path}")
        if len(records) != len(vectors) or len({r["id"] for r in records}) != len(records) or not records:
            raise ValueError("Vector/ID count mismatch, duplicate IDs or empty corpus")
        matrix = normalize(vectors)
        start = perf_counter()
        path.mkdir(parents=True)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        np.save(path / "vectors.npy", matrix)
        (path / "records.json").write_text(json.dumps(records, indent=2) + "\n")
        faiss.write_index(index, str(path / "flat.faiss"))
        payload = json.dumps(records, sort_keys=True).encode()
        digest = hashlib.sha256(payload + matrix.tobytes()).hexdigest()
        (path / "manifest.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "sha256": digest,
                    "source_generation": source_generation,
                    "model": model,
                    "dimension": matrix.shape[1],
                    "count": len(matrix),
                    "metric": "cosine_via_normalized_float32_inner_product",
                    "build_ms": (perf_counter() - start) * 1000,
                },
                indent=2,
            )
            + "\n"
        )

    def build_ann(self):
        start = perf_counter()
        dimension = self.vectors.shape[1]
        matrix = np.ascontiguousarray(self.vectors)
        self.hnsw = faiss.IndexHNSWFlat(dimension, 24, faiss.METRIC_INNER_PRODUCT)
        self.hnsw.hnsw.efConstruction = 80
        self.hnsw.add(matrix)
        nlist = max(1, min(64, len(matrix) // 40))
        self.ivf = faiss.IndexIVFFlat(
            faiss.IndexFlatIP(dimension), dimension, nlist, faiss.METRIC_INNER_PRODUCT
        )
        self.ivf.train(matrix)
        self.ivf.add(matrix)
        faiss.write_index(self.hnsw, str(self.path / "hnsw.faiss"))
        faiss.write_index(self.ivf, str(self.path / "ivf.faiss"))
        return {"build_ms": (perf_counter() - start) * 1000, "nlist": nlist, "M": 24, "efConstruction": 80}

    def search(self, vector, *, eligible=None, k=5, plan="P05", mode="exact", ef_search=64, nprobe=4):
        if k < 1:
            raise ValueError("k must be positive")
        if plan not in ("P05", "P06", "P07", "P08") or mode not in ("exact", "approximate"):
            raise ValueError("Unknown retrieval plan or mode")
        if plan in ("P07", "P08") and mode != "approximate":
            raise ValueError("ANN plans cannot satisfy an exact contract")
        query = normalize(np.asarray(vector).reshape(1, -1))
        if query.shape[1] != self.vectors.shape[1]:
            raise ValueError("Embedding dimension mismatch")
        start = perf_counter()
        work = Work()
        allowed = set(self.ids if eligible is None else eligible)
        unknown = allowed - self.positions.keys()
        if unknown:
            raise ValueError("Eligible IDs are not in this vector generation")
        if not allowed:
            return {
                "plan": plan,
                "mode": mode,
                "hits": [],
                "work": work.model_dump(),
                "elapsed_ms": (perf_counter() - start) * 1000,
                "complete": True,
            }
        selected = np.asarray(sorted(self.positions[oid] for oid in allowed), dtype="int64")
        if plan == "P05":
            subset = faiss.IndexFlatIP(query.shape[1])
            subset.add(np.ascontiguousarray(self.vectors[selected]))
            work.vector_build_rows = len(selected)
            index, mapping, maxn = subset, selected, len(selected)
        else:
            index, mapping, maxn = self.flat, np.arange(len(self.ids)), len(self.ids)
            if plan == "P07":
                if self.hnsw is None:
                    self.hnsw = faiss.read_index(str(self.path / "hnsw.faiss"))
                self.hnsw.hnsw.efSearch = ef_search
                index = self.hnsw
            elif plan == "P08":
                if self.ivf is None:
                    self.ivf = faiss.read_index(str(self.path / "ivf.faiss"))
                index = self.ivf
        budget = min(maxn, max(k + 1, 2 * k))
        while True:
            if plan == "P08":
                selector = faiss.IDSelectorBatch(selected)
                params = faiss.SearchParametersIVF(nprobe=min(nprobe, index.nlist), sel=selector)
                distances, positions = index.search(query, budget, params=params)
                # IVF real visited distance computations; global faiss counter reset per call.
                # Do not invent a visited count: the external report uses Faiss stats below.
            else:
                distances, positions = index.search(query, budget)
            work.scanned += len(positions[0])
            if plan in ("P05", "P06"):
                work.vector_comparisons += maxn  # Every Flat expansion scans every vector again.
            hits = []
            for dist, pos in zip(distances[0], positions[0]):
                if pos < 0:
                    continue
                oid = self.ids[int(mapping[pos])]
                if oid in allowed:
                    hits.append({"id": oid, "score": float(dist)})
            hits.sort(key=lambda h: (-h["score"], h["id"]))
            boundary = float(distances[0][-1])
            # Strict boundary resolves ties before declaring exact filtered top-k.
            if budget == maxn or (len(hits) >= k and hits[k - 1]["score"] > boundary):
                break
            budget = min(maxn, budget * 2)
        return {
            "plan": plan,
            "mode": mode,
            "hits": hits[:k],
            "work": work.model_dump(),
            "elapsed_ms": (perf_counter() - start) * 1000,
            "complete": plan in ("P05", "P06"),
            "distance_work_measured": plan in ("P05", "P06"),
            "qualification": "Exact over stored float32 cosine vectors"
            if plan in ("P05", "P06")
            else "Approximate candidates; recall requires independent exact-reference evaluation",
            "parameters": {"ef_search": ef_search, "nprobe": nprobe},
        }
