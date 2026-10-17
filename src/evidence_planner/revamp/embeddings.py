"""Bounded resumable embeddings with endpoint/model and compatibility-anchor checks."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from evidence_planner.provider import Voyager
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

MODEL = "qwen3-embedding-4b"
DIMENSION = 2560
ANCHOR = "Research evidence: measurements, experimental conditions, and document provenance."


def contract(response, matrix, endpoint):
    headers = response.get("gateway_headers") or {}
    return {"requested_model": MODEL, "served_model": response["response"].get("model"),
            "model_variant": headers.get("x-obleth-model-variant"), "endpoint_sha256": endpoint,
            "dimension": matrix.shape[1], "anchor_text_sha256": digest(ANCHOR),
            "qualification": "Endpoint/served identity plus repeated numerical anchor checks; the service does not expose a guaranteed weights revision."}


def compatible_anchor(reference, candidate):
    a, b = np.asarray(reference, dtype="float64"), np.asarray(candidate, dtype="float64")
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.linalg.norm(a) or not np.linalg.norm(b):
        raise ValueError("Invalid embedding compatibility anchor")
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    if np.max(np.abs(a-b)) > 1e-4 or float(a @ b) < 1-1e-5:
        raise ValueError("Embedding service changed representation; do not mix generations")


def embed_texts(texts, *, cache_root, allow_requests=False, provider_factory=Voyager):
    """Exact text deduplication, 24+one-anchor inputs per batch, at most two concurrent requests."""
    if not texts:
        raise ValueError("Empty embedding input population")
    load_dotenv(override=False)
    endpoint = digest(os.getenv("VOYAGER_BASE_URL", "https://openai.rc.asu.edu/v1").rstrip("/"))
    unique = sorted(set(texts))
    batches = [unique[i:i+24] for i in range(0, len(unique), 24)]
    cache = Path(cache_root)
    cache.mkdir(parents=True, exist_ok=True)

    def batch(values):
        identity = digest([endpoint, MODEL, ANCHOR, values])
        array, metadata = cache / (identity+".npy"), cache / (identity+".json")
        hit = array.exists() and metadata.exists()
        if hit:
            saved, vectors = read(metadata), np.load(array, allow_pickle=False)
            if saved["input_identity"] != identity or saved["array_sha256"] != sha(array):
                raise ValueError("Corrupt staged embedding batch")
        else:
            if not allow_requests:
                raise FileNotFoundError("Embedding batch missing; explicit --embed permits Voyager requests")
            api = provider_factory(timeout=150)
            try:
                vectors, response = api.embed([ANCHOR, *values], model=MODEL)
            finally:
                api.close()
            if vectors.shape != (len(values)+1, DIMENSION) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
                raise ValueError("Invalid embedding dimensions, zero or non-finite vectors")
            with array.with_suffix(".tmp").open("wb") as f:
                np.save(f, vectors, allow_pickle=False)
            array.with_suffix(".tmp").replace(array)
            saved = {"input_identity": identity, "contract": contract(response, vectors, endpoint),
                     "array_sha256": sha(array), "elapsed_ms": response["elapsed_ms"],
                     "provider_replayed": response["replayed"]}
            atomic_json(metadata, saved)
        if vectors.shape != (len(values)+1, DIMENSION) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Invalid staged embedding matrix")
        return values, vectors, saved, hit, {"path": str(metadata), "sha256": sha(metadata),
                                           "array_path": str(array), "array_sha256": sha(array)}

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(batch, batches))
    expected = results[0][2]["contract"]
    anchor = results[0][1][0]
    mapping, evidence = {}, []
    for values, vectors, saved, _, binding in results:
        if saved["contract"] != expected:
            raise ValueError("Embedding batches have incompatible served identities")
        compatible_anchor(anchor, vectors[0])
        mapping.update(zip(values, vectors[1:], strict=True))
        evidence.append(binding)
    matrix = np.asarray([mapping[t] for t in texts], dtype="float32")
    provenance = {"contract": expected, "anchor_sha256": digest(anchor.tolist()), "batches": evidence,
                  "input_records": len(texts), "distinct_texts": len(unique), "logical_batches": len(results),
                  "stage_hits": sum(r[3] for r in results),
                  "fresh_requests": sum(not r[3] and not r[2]["provider_replayed"] for r in results),
                  "provider_replays": sum(not r[3] and r[2]["provider_replayed"] for r in results)}
    return matrix, anchor, provenance


def embed_query(text, contract_expected, anchor, *, provider_factory=Voyager):
    load_dotenv(override=False)
    endpoint = digest(os.getenv("VOYAGER_BASE_URL", "https://openai.rc.asu.edu/v1").rstrip("/"))
    api = provider_factory(timeout=150)
    try:
        vectors, response = api.embed([ANCHOR, text], model=MODEL)
    finally:
        api.close()
    if vectors.shape != (2, DIMENSION) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Invalid query embedding")
    if contract(response, vectors, endpoint) != contract_expected:
        raise ValueError("Query/document embedding contracts differ")
    compatible_anchor(anchor, vectors[0])
    return vectors[1], {"provider_replayed": response["replayed"], "elapsed_ms": response["elapsed_ms"]}
