"""Restartable, bounded-concurrency embedding of actual Docling paragraphs."""

import fcntl
import hashlib
import json
import os
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np

from .provider import Voyager
from .vectors import VectorStore


def text_records(manifests):
    records = []
    for m in manifests:
        if m["status"] != "complete":
            continue
        path = Path(m["output"])
        raw = json.loads((path / "document.json").read_text())
        for i, t in enumerate(raw["texts"]):
            text = t.get("text", "").strip()
            if len(text) < 60 or t.get("label") in ("page_header", "page_footer", "reference"):
                continue
            for offset in range(0, len(text), 1100):
                records.append(
                    {
                        "id": f"{path.parent.name}-text{i}-{offset}",
                        "paper_id": path.parent.name,
                        "content": text[max(0, offset - 100) : offset + 1100],
                        "representation": "docling_extracted_text",
                        "source_sha256": m["config"]["sha256"],
                        "extraction_run": m["runid"],
                        "provenance": t.get("prov", []),
                        "label": t.get("label"),
                    }
                )
    return records


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def build_text_index(
    records,
    *,
    name="corpus",
    model="qwen3-embedding-4b",
    batch_size=24,
    workers=2,
    root="data",
    progress=None,
    provider_factory=Voyager,
    deduplicate_inputs=False,
):
    if not records or not 1 <= workers <= 4 or not 1 <= batch_size <= 64:
        raise ValueError("Nonempty records, 1–4 workers and 1–64 batch size required")
    root = Path(root)
    identity = [records, model] + (["exact_text_input_dedup_v1"] if deduplicate_inputs else [])
    generation = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    target = root / "indexes" / f"{name}-text-{generation}"
    if target.exists():
        index = VectorStore(target)
        try:
            return {"index": str(target), "manifest": index.manifest, "resumed_complete": True}
        finally:
            index.close()
    texts = [r["content"] for r in records]
    positions = list(range(len(records)))
    if deduplicate_inputs:
        distinct = sorted(set(texts))
        unique_positions = {t: i for i, t in enumerate(distinct)}
        positions = [unique_positions[t] for t in texts]
        texts = list(distinct)
    multiplicities = np.bincount(positions, minlength=len(texts))
    stage = root / "cache" / "embedding-stages" / generation
    stage.mkdir(parents=True, exist_ok=True)
    lock = (stage / "build.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("This exact embedding generation is already being built") from None
    started = perf_counter()
    progress = Path(progress or stage / "progress.json")
    progress.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "status": "embedding",
        "generation": generation,
        "model": model,
        "records": len(records),
        "embedding_inputs": len(texts),
        "input_deduplication": "exact_content_identity" if deduplicate_inputs else "disabled",
        "completed_inputs": 0,
        "completed_records": 0,
        "completed_batches": 0,
        "stage_hits": 0,
        "provider_replays": 0,
        "fresh_requests": 0,
        "batch_size": batch_size,
        "workers": workers,
        "target": str(target),
    }

    locks, guard = {}, Lock()

    def embed(batch_id):
        first = batch_id * batch_size
        batch_texts = texts[first : first + batch_size]
        key = hashlib.sha256(json.dumps([model, batch_texts], sort_keys=True).encode()).hexdigest()
        with guard:
            batch_lock = locks.setdefault(key, Lock())
        with batch_lock:
            array_path, metadata_path = stage / f"{key}.npy", stage / f"{key}.json"
            if array_path.exists() and metadata_path.exists():
                meta = json.loads(metadata_path.read_text())
                batch = np.load(array_path, allow_pickle=False)
                if meta["sha256"] != hashlib.sha256(batch.tobytes()).hexdigest() or batch.shape != tuple(
                    meta["shape"]
                ):
                    raise ValueError("Corrupt staged embedding batch; no index published")
                return batch_id, array_path, dict(meta, stage_hit=True)
            api = provider_factory(timeout=120)
            try:
                batch, response = api.embed(batch_texts, model=model)
            finally:
                api.close()
            if (
                batch.ndim != 2
                or len(batch) != len(batch_texts)
                or not np.isfinite(batch).all()
                or np.any(np.linalg.norm(batch, axis=1) == 0)
            ):
                raise ValueError("Invalid embedding shape or nonfinite/zero vectors")
            meta = {
                "shape": list(batch.shape),
                "sha256": hashlib.sha256(batch.tobytes()).hexdigest(),
                "original_request_ms": response["elapsed_ms"],
                "provider_replayed": response["replayed"],
                "stage_hit": False,
            }
            temp = array_path.with_suffix(f".{batch_id}.tmp")
            with temp.open("wb") as out:
                np.save(out, batch, allow_pickle=False)
            temp.replace(array_path)
            atomic_json(metadata_path, meta)
            return batch_id, array_path, meta

    total = (len(texts) + batch_size - 1) // batch_size
    completed = {}
    try:
        atomic_json(progress, state)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            next_id = 0
            pending = {}
            while next_id < min(workers, total):
                pending[pool.submit(embed, next_id)] = next_id
                next_id += 1
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future)
                    batch_id, array_path, meta = future.result()
                    completed[batch_id] = (array_path, meta)
                    state["completed_batches"] += 1
                    first = batch_id * batch_size
                    state["completed_inputs"] += meta["shape"][0]
                    state["completed_records"] += int(multiplicities[first : first + meta["shape"][0]].sum())
                    state["stage_hits"] += int(meta["stage_hit"])
                    state["provider_replays"] += int(not meta["stage_hit"] and meta["provider_replayed"])
                    state["fresh_requests"] += int(not meta["stage_hit"] and not meta["provider_replayed"])
                    atomic_json(progress, state)
                    print(
                        json.dumps(
                            {
                                k: state[k]
                                for k in ("completed_records", "records", "stage_hits", "fresh_requests")
                            }
                        ),
                        flush=True,
                    )
                    if next_id < total:
                        pending[pool.submit(embed, next_id)] = next_id
                        next_id += 1
        dimension = completed[0][1]["shape"][1]
        assembled = np.lib.format.open_memmap(
            stage / "assembled.npy", mode="w+", dtype="float32", shape=(len(texts), dimension)
        )
        for i in range(total):
            path, meta = completed[i]
            if meta["shape"][1] != dimension:
                raise ValueError("Embedding dimension changed during generation; no index published")
            batch = np.load(path, allow_pickle=False)
            assembled[i * batch_size : i * batch_size + len(batch)] = batch
        assembled.flush()
        expanded = assembled
        if deduplicate_inputs:
            expanded = np.lib.format.open_memmap(
                stage / "expanded.npy", mode="w+", dtype="float32", shape=(len(records), dimension)
            )
            for start in range(0, len(records), 1024):
                expanded[start : start + 1024] = assembled[positions[start : start + 1024]]
            expanded.flush()
        target.parent.mkdir(parents=True, exist_ok=True)
        state["status"] = "publishing"
        atomic_json(progress, state)
        with tempfile.TemporaryDirectory(prefix="text-index-building-", dir=target.parent) as temp:
            built = Path(temp) / "index"
            VectorStore.build(built, records, expanded, model=model, source_generation=generation)
            built.rename(target)
        state.update(status="complete", elapsed_ms=(perf_counter() - started) * 1000)
        atomic_json(progress, state)
        index = VectorStore(target)
        try:
            return {"index": str(target), "manifest": index.manifest, "embedding_stage": state}
        finally:
            index.close()
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__)
        atomic_json(progress, state)
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
