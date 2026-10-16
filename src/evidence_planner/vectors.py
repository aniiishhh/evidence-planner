"""FAISS exact/ANN access paths with stable IDs and explicit quality contracts."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from .models import Work
from .vector_metadata import FIELDS, VectorMetadata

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
        loaded = perf_counter()
        self.flat = faiss.read_index(str(self.path / "flat.faiss"))
        self.flat_load_ms = (perf_counter() - loaded) * 1000
        # Bound float32 dot-product roundoff once per immutable generation.
        # FAISS kernels can reduce identical rows in different orders; a raw
        # float32 score cannot safely define either a stable tie or a boundary.
        self.maximum_vector_norm = max(
            float(np.sqrt(np.einsum("ij,ij->i", chunk, chunk, dtype=np.float64).max()))
            for start in range(0, len(self.ids), 1024)
            for chunk in [self.vectors[start : start + 1024]]
        )
        self.hnsw = None
        self.ivf = None
        self.metadata = VectorMetadata(self.path, self.records, self.manifest["sha256"])

    def record(self, oid):
        return self.metadata.record(self.positions[oid])

    def close(self):
        self.metadata.close()

    def estimated_ann_load_ms(self, plan):
        if (plan == "P07" and self.hnsw is not None) or (plan == "P08" and self.ivf is not None):
            return 0.0
        file = self.path / ("hnsw.faiss" if plan == "P07" else "ivf.faiss")
        # A measured local file-reader rate gives an initial startup estimate;
        # it is explicitly separate from the calibrated warm search cost.
        return self.flat_load_ms * file.stat().st_size / (self.path / "flat.faiss").stat().st_size

    def preload_ann(self):
        timings = {}
        for plan, name, attribute in (("P07", "hnsw.faiss", "hnsw"), ("P08", "ivf.faiss", "ivf")):
            if (self.path / name).exists() and getattr(self, attribute) is None:
                start = perf_counter()
                setattr(self, attribute, faiss.read_index(str(self.path / name)))
                timings[plan] = (perf_counter() - start) * 1000
        return timings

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

    def search(
        self, vector, *, eligible=None, filters=None, k=5, plan="P05", mode="exact", ef_search=64, nprobe=4
    ):
        if k < 1:
            raise ValueError("k must be positive")
        if plan not in ("P05", "P06", "P07", "P08") or mode not in ("exact", "approximate"):
            raise ValueError("Unknown retrieval plan or mode")
        if plan == "P07" and mode != "approximate":
            raise ValueError("ANN plans cannot satisfy an exact contract")
        query = normalize(np.asarray(vector).reshape(1, -1))
        if query.shape[1] != self.vectors.shape[1]:
            raise ValueError("Embedding dimension mismatch")
        start = perf_counter()
        canonical_query = query[0].astype("float64")
        unit_roundoff = float(np.finfo(np.float32).eps)  # Conservative: twice IEEE unit roundoff.
        dimension_error = query.shape[1] * unit_roundoff
        if dimension_error >= 1:
            raise ValueError("Vector dimension is too large for a safe float32 search boundary")
        roundoff_guard = (
            dimension_error
            / (1 - dimension_error)
            * self.maximum_vector_norm
            * float(np.linalg.norm(canonical_query))
        )
        canonical_scores = {}
        work = Work()
        if filters is not None:
            if (
                eligible is not None
                or set(filters) - set(FIELDS)
                or any(not isinstance(v, str) for v in filters.values())
            ):
                raise ValueError("Use metadata filters or explicit eligible IDs with supported string fields")
            if plan in ("P05", "P08"):
                eligible = [self.ids[p] for p in self.metadata.positions(filters, work)]
        decisions = {}
        index_load_ms = 0.0
        allowed = None if eligible is None else set(eligible)
        unknown = allowed - self.positions.keys() if allowed is not None else set()
        if unknown:
            raise ValueError("Eligible IDs are not in this vector generation")
        if allowed is not None and not allowed:
            return {
                "plan": plan,
                "mode": mode,
                "hits": [],
                "work": work.model_dump(),
                "elapsed_ms": (perf_counter() - start) * 1000,
                "complete": True,
            }
        selected = None
        if plan in ("P05", "P08"):
            selected = (
                np.arange(len(self.ids), dtype="int64")
                if allowed is None
                else np.asarray(sorted(self.positions[oid] for oid in allowed), dtype="int64")
            )
        if plan == "P05":
            subset = faiss.IndexFlatIP(query.shape[1])
            subset.add(np.ascontiguousarray(self.vectors[selected]))
            work.vector_build_rows = len(selected)
            index, mapping, maxn = subset, selected, len(selected)
        else:
            index, mapping, maxn = self.flat, np.arange(len(self.ids)), len(self.ids)
            if plan == "P07":
                if self.hnsw is None:
                    loading = perf_counter()
                    self.hnsw = faiss.read_index(str(self.path / "hnsw.faiss"))
                    index_load_ms = (perf_counter() - loading) * 1000
                self.hnsw.hnsw.efSearch = ef_search
                index = self.hnsw
            elif plan == "P08":
                if self.ivf is None:
                    loading = perf_counter()
                    self.ivf = faiss.read_index(str(self.path / "ivf.faiss"))
                    index_load_ms = (perf_counter() - loading) * 1000
                index = self.ivf
                if mode == "exact" and (
                    not isinstance(index, faiss.IndexIVFFlat)
                    or index.metric_type != faiss.METRIC_INNER_PRODUCT
                    or nprobe < index.nlist
                ):
                    raise ValueError("Exact IVF requires probing every inverted list")
        budget = min(maxn, max(k + 1, 2 * k))
        while True:
            if plan == "P08":
                selector = faiss.IDSelectorBatch(selected)
                params = faiss.SearchParametersIVF(nprobe=min(nprobe, index.nlist), max_codes=0, sel=selector)
                distances, positions = index.search(query, budget, params=params)
                # Unfilled slots mean this fixed probe set has been exhausted;
                # requesting a longer output prefix cannot discover new cells.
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
                if allowed is None or oid in allowed:
                    if filters and plan in ("P06", "P07"):
                        position = int(mapping[pos])
                        if position not in decisions:
                            decisions[position] = self.metadata.matches(position, filters, work)
                        if not decisions[position]:
                            continue
                    hits.append({"id": oid, "position": int(mapping[pos])})
            missing = [h["position"] for h in hits if h["position"] not in canonical_scores]
            for offset in range(0, len(missing), 256):
                batch = missing[offset : offset + 256]
                # One deterministic float64 reduction for every access path.
                # Inputs remain the original stored normalized float32 vectors.
                values = np.einsum(
                    "ij,j->i", self.vectors[batch], canonical_query, dtype=np.float64, optimize=False
                )
                canonical_scores.update(zip(batch, map(float, values)))
            hits = [{"id": h["id"], "score": canonical_scores[h["position"]]} for h in hits]
            hits.sort(key=lambda h: (-h["score"], h["id"]))
            boundary = float(distances[0][-1])
            # Include the worst-case float32 reduction error before excluding
            # unseen vectors. Stable ties use canonical scores, never raw kernels.
            if (
                (plan == "P08" and np.any(positions[0] < 0))
                or budget == maxn
                or (len(hits) >= k and hits[k - 1]["score"] > boundary + roundoff_guard)
            ):
                break
            budget = min(maxn, budget * 2)
        exact = plan in ("P05", "P06") or (
            plan == "P08"
            and isinstance(index, faiss.IndexIVFFlat)
            and index.metric_type == faiss.METRIC_INNER_PRODUCT
            and nprobe >= index.nlist
        )
        return {
            "plan": plan,
            "mode": mode,
            "hits": hits[:k],
            "work": work.model_dump(),
            "elapsed_ms": (perf_counter() - start) * 1000,
            "complete": exact,
            "distance_work_measured": plan in ("P05", "P06"),
            "index_load_ms": index_load_ms,
            "canonical_score_rows": len(canonical_scores),
            "scoring": "float64 canonical inner product over stored normalized float32 vectors; stable score/id order",
            "float32_boundary_roundoff_guard": roundoff_guard,
            "qualification": "Exact over stored float32 cosine vectors"
            if exact
            else "Approximate candidates; recall requires independent exact-reference evaluation",
            "parameters": {"ef_search": ef_search, "nprobe": nprobe},
            "exactness_certificate": "all IVF lists probed; max_codes=0; exact selector; unquantized vectors"
            if plan == "P08" and exact
            else None,
        }
