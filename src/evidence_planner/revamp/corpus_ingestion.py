"""Resumable expansion of the real corpus using the validated revamp extractors.

No QA targets or manual visual labels enter extraction. The 15-paper generation
is retained verbatim; this stage interprets only papers absent from that base.
"""

import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import time

import httpx
import pymupdf

from evidence_planner.provider import Voyager
from evidence_planner.revamp import expansion
from evidence_planner.revamp.composite_units import normalize
from evidence_planner.revamp.fast_provider import FastProvider
from evidence_planner.revamp.schema_provider import table_schema
from evidence_planner.revamp.source_adapter import adapt, box, digest, read, sha
from evidence_planner.revamp.unit_normalization import normalize_table
from evidence_planner.revamp.unit_publication import raw_values, validate_proofs
from evidence_planner.text_indexing import atomic_json

BASE = Path("data/revamp/corpus-v1")
OUT = Path("artifacts/revamp/corpus-v1")
CODE = ["src/evidence_planner/revamp/" + name + ".py" for name in (
    "corpus_ingestion", "expansion", "source_adapter", "table_extraction", "reliable_tables",
    "figure_extraction", "schema_provider", "fast_provider", "unit_normalization", "composite_units")]
POLICY = {
    "primary_table_model": "qwen36-27b", "primary_figure_model": "gemma4-31b-it",
    "chart_point_model": "qwen36-27b", "embedding_model": "qwen3-embedding-4b",
    "fallback": "Existing DeepSeek/DeepInfra transport on provider errors only",
    "circuit_breaker": "After three transport failures or two calls exceeding30s per primary model, use validated fallback in this process",
    "bounded_interpretation": "At most two attempts per existing table/figure stage",
    "numbers": "Original PDF word selection and geometry checks; no model-transcribed table scalars",
    "uncertainty": "Quarantine unsupported output; unknown units/ownership stay unknown; chart estimates never exact numerical facts",
    "qa_in_ingestion": False,
}


class IngestionProvider:
    """Preserve Qwen/Gemma roles, with a bounded service-health fallback."""

    failures = Counter()
    slow = Counter()
    lock = threading.Lock()

    def __init__(self, timeout=90):
        self.primary = Voyager(cache="data/cache/corpus-ingestion-v1/voyager", timeout=min(timeout, 90))
        self.fallback = None

    def request(self, endpoint, payload, **kwargs):
        actual = table_schema(payload)
        if "source_table" in actual.get("response_format", {}).get("json_schema", {}).get("name", ""):
            actual["max_tokens"] = 24000
        model = actual["model"]
        with self.lock:
            bypass = self.failures[model] >= 3 or self.slow[model] >= 2
        if not bypass:
            try:
                result = self.primary.request(endpoint, actual, **kwargs)
                if result.get("elapsed_ms", 0) > 30000:
                    with self.lock:
                        self.slow[model] += 1
                return result
            except (RuntimeError, httpx.HTTPError):
                with self.lock:
                    self.failures[model] += 1
        if self.fallback is None:
            self.fallback = FastProvider(cache="data/cache/corpus-ingestion-v1/openrouter", timeout=90)
        return self.fallback.request(endpoint, actual, **kwargs)

    def close(self):
        self.primary.close()
        if self.fallback:
            self.fallback.close()


def pinned_base():
    path = BASE / "base.json"
    if not path.exists():
        active = read("artifacts/revamp/active.json")
        descriptor = read(active["descriptor"])
        BASE.mkdir(parents=True, exist_ok=True)
        atomic_json(path, {"descriptor_path": active["descriptor"], "descriptor": descriptor})
    return read(path)


def inventory(paper, extraction):
    """Docling detections provide identities; VLM supplies visual type later."""
    raw = read(Path(extraction["output"]) / "document.json")
    crops = read(Path(extraction["output"]) / "regions.json")
    rows = []
    for kind, key in (("table", "tables"), ("picture", "pictures")):
        for index, item in enumerate(raw[key]):
            text = " ".join(raw["texts"][int(r["$ref"].rsplit("/", 1)[-1])]["text"]
                            for r in item.get("captions", []) if r["$ref"].startswith("#/texts/"))
            local = [c | {"image_sha256": sha(c["crop"]), "pixel_size": c["transform"]["pixel_size"]}
                     for c in crops if c["kind"] == kind and c["index"] == index]
            prompt = bool(re.search(r"\b(?:system|evaluation) prompts?\b", text, re.I))
            rows.append({"id": f"{paper['paper_id']}-{kind}-{index}", "paper_id": paper["paper_id"],
                "docling_ref": item["self_ref"], "visual_kind": "table" if kind == "table" else "unresolved",
                "visual_subtype": "tabular" if kind == "table" else "system_prompt" if prompt else "automatic_visual",
                "disposition": "retain_for_ingestion_development", "review_note": "Automatic detection; no human visual label",
                "original_caption": text, "source_confirmed_label": None, "regions": local})
    return rows


def geometry_view(paper):
    """Retain raw extraction; detach only prov entries with invalid rectangles.

    Detached marks stay in the derived node and the audit ledger. No invented
    box is attached, and unanchored text is excluded by the existing adapter.
    """
    document = read(paper["document_path"])
    ledger = []
    for kind in ("texts", "tables", "pictures"):
        for node in document[kind]:
            valid, invalid = [], []
            for prov in node.get("prov", []):
                try:
                    box(document, prov)
                    valid.append(prov)
                except ValueError:
                    invalid.append(prov)
            if invalid:
                node["prov"] = valid
                node["unusable_original_provenance"] = invalid
                ledger.append({"ref": node["self_ref"], "text": node.get("text"), "invalid_prov": invalid})
    if not ledger:
        return paper
    path = BASE / "source-views" / (paper["paper_id"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, document)
    return paper | {"original_document_path": paper["document_path"],
        "original_document_sha256": paper["document_sha256"], "document_path": str(path),
        "document_sha256": sha(path), "invalid_geometry_ledger": ledger,
        "geometry_policy": "Raw nodes retained; invalid anchors detached, no coordinates invented"}


def sharper_anchors(pack):
    """Supply readable original-PDF crops without changing any source geometry."""
    by_id = {a["id"]: a for a in pack["anchors"]}
    paper = pack["paper"]
    folder = Path(paper["document_path"]).parent / "revamp-corpus-v1"
    with pymupdf.open(paper["pdf_path"]) as pdf:
        for region in pack["regions"]:
            for aid in region["anchor_ids"]:
                anchor = by_id[aid]
                if not anchor.get("crop_path"):
                    continue
                rect = pymupdf.Rect(anchor["bbox_pdf_top_left"])
                dpi = min(288, 2200 * 72 / max(rect.width, 1))
                if dpi <= anchor.get("transform", {}).get("dpi", 144):
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / (digest([aid, list(rect), round(dpi)])[:24] + ".png")
                if not path.exists():
                    pdf[anchor["page"]-1].get_pixmap(clip=rect, dpi=round(dpi), alpha=False).save(path)
                anchor["original_crop"] = {k: anchor[k] for k in ("crop_path", "crop_sha256", "transform")}
                anchor.update(crop_path=str(path), crop_sha256=sha(path),
                    transform={"dpi": round(dpi), "pdf_rect": list(rect),
                               "pixel_size": [round(rect.width*dpi/72), round(rect.height*dpi/72)]})


def prepare():
    BASE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    base = pinned_base()
    existing = {json.loads(line)["paper_id"] for line in
                (Path(base["descriptor"]["path"]) / "canonical.jsonl").open()}
    corpus = read("data/corpus/manifest.json")
    extractions = {e["paper_id"]: e for e in read("artifacts/extraction-corpus.json")}
    bindings = {p: sha(p) for p in [*CODE, "data/corpus/manifest.json", "artifacts/extraction-corpus.json"]}
    manifest_path = BASE / "manifest.json"
    if manifest_path.exists():
        saved = read(manifest_path)
        if saved["bindings"] == bindings:
            return saved
        if any((OUT / "results").glob("*.json")):
            raise ValueError("Frozen ingestion changed; use a new version rather than overwrite staged data")
        # Preparation-only repairs can reuse already verified paper packs; no
        # inference output exists to silently reinterpret under changed code.
        atomic_json(OUT / "preparation-before-repair.json", saved)
    packs, failures = [], []
    for source in corpus["papers"]:
        pid = source["paper_id"]
        if pid in existing:
            continue
        extraction = extractions[pid]
        if extraction["status"] != "complete" or source["sha256"] != extraction["config"]["sha256"]:
            raise ValueError("Unpinned/incomplete source extraction")
        folder = Path(extraction["output"])
        title = source["title"]
        short = title.split(":", 1)[0]
        paper = source | {"short_name": short if len(short) <= 70 else source.get("slug", title[:70]),
            "pdf_sha256": source["sha256"], "pdf_pages": source["pages"],
            "document_path": str(folder / "document.json"), "document_sha256": sha(folder / "document.json"),
            "crop_manifest_path": str(folder / "regions.json"), "crop_manifest_sha256": sha(folder / "regions.json"),
            "revamp_role": "automated_corpus_expansion_not_independent_human_gold"}
        paper = geometry_view(paper)
        path = OUT / "packs" / (pid + ".json")
        try:
            if path.exists() and read(path)["paper"] == paper:
                pack = read(path)
            else:
                pack = adapt(paper, inventory(paper, extraction), [])
                sharper_anchors(pack)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(path, pack)
            packs.append({"paper_id": pid, "path": str(path), "sha256": sha(path),
                          "regions": len(pack["regions"]), "passages": len(pack["passages"])})
        except (ValueError, KeyError, IndexError) as error:
            failures.append({"paper_id": pid, "error_type": type(error).__name__, "message": str(error)[:240]})
        print(json.dumps({"phase": "prepare", "paper_id": pid, "done": len(packs), "blocked": len(failures)}), flush=True)
    manifest = {"protocol": "revamp-corpus-ingestion-v1", "status": "prepared" if not failures else "source_errors",
        "base": base, "bindings": bindings, "policy": POLICY, "packs": packs, "source_errors": failures,
        "target_papers": len(corpus["papers"]), "retained_base_papers": len(existing),
        "new_regions": sum(e["regions"] for e in packs)}
    atomic_json(manifest_path, manifest)
    return manifest


def ingest(workers=6, limit=None):
    manifest = prepare()
    if manifest["source_errors"]:
        raise ValueError("Resolve source-pack errors before launching corpus ingestion")
    # The historical runner is configured once, in this dedicated process.
    expansion.OUT, expansion.CODE, expansion.Voyager = OUT, CODE, IngestionProvider
    expansion.NUMERIC_TYPES = expansion.NUMERIC_TYPES | {"automatic_visual"}
    jobs = [(entry, region) for entry in manifest["packs"] for region in read(entry["path"])["regions"]]
    if limit:
        jobs = jobs[:limit]
    total, completed = len(jobs), []

    @lru_cache(maxsize=8)
    def source_pack(path, expected):
        if sha(path) != expected:
            raise ValueError("Source pack changed")
        return read(path)

    def one(entry, region):
        pack = source_pack(entry["path"], entry["sha256"])
        saved = expansion.run_region(pack, region, {}, allow_requests=True)
        result = saved["result"]
        # Same general source-definition/compound-header rules as the pilot.
        if "-table-" in region["id"] and result.get("accepted"):
            normalized, _ = normalize_table(pack, result)
            normalized, _ = normalize(pack, normalized)
            if raw_values(normalized) != raw_values(result):
                raise ValueError("Normalization changed a source scalar")
            validate_proofs(pack, normalized)
            result = normalized
        target = OUT / "normalized" / (region["id"] + ".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(target, saved | {"result": result})
        return {"region_id": region["id"], "paper_id": entry["paper_id"], "path": str(target),
                "sha256": sha(target), "status": result["status"],
                "accepted": len(result.get("accepted", [])), "requests": len(result.get("saved_responses", []))}

    started = time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, e, r): r["id"] for e, r in jobs}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                result = {"region_id": futures[future], "status": "worker_error", "error_type": type(error).__name__}
            completed.append(result)
            progress = {"phase": "ingestion", "done": len(completed), "total": total,
                        "elapsed_seconds": round(time()-started, 1), "status_counts": dict(Counter(r["status"] for r in completed)),
                        "outputs": sorted(completed, key=lambda r: r["region_id"])}
            atomic_json(OUT / "progress.json", progress)
            print(json.dumps({k: progress[k] for k in ("phase", "done", "total", "elapsed_seconds", "status_counts")}), flush=True)
    manifest.update(status="staged" if not limit and all("path" in r for r in completed) else "partial",
                    outputs=sorted(completed, key=lambda r: r["region_id"]))
    atomic_json(BASE / "manifest.json", manifest)
    return manifest
