"""Resumable, question-independent expansion of the frozen 15-paper cohort."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import pymupdf

from evidence_planner.provider import Voyager
from evidence_planner.revamp.figure_extraction import prepare_figure, run_bounded
from evidence_planner.revamp.publication import inputs
from evidence_planner.revamp.reliable_tables import context_bundle, run_pipeline
from evidence_planner.revamp.source_adapter import adapt, digest, read, sha
from evidence_planner.revamp.table_extraction import prepare_case
from evidence_planner.text_indexing import atomic_json as _atomic_json

BASE = Path("data/revamp/full-pilot-v1")
OUT = Path("artifacts/revamp/full-pilot-v1")
NUMERIC_TYPES = {"grouped_bar", "log_x_line", "dual_axis_line", "multi_panel_bar", "table_and_bar"}
CODE = [
    __file__.split("Group Project/")[-1],
    "scripts/expand_revamp_pilot.py",
    *[
        f"src/evidence_planner/revamp/{name}.py"
        for name in ("source_adapter", "reliable_tables", "table_extraction", "figure_extraction")
    ],
]


def atomic_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(Path(path), value)


def prepare():
    cohort_path = "data/revamp/pilot-v1/manifest.json"
    cohort = read(cohort_path)
    inventory = read(cohort["inventory_path"])["regions"]
    panels = read(cohort["panel_views_path"])["views"]
    outputs = []
    for paper in cohort["papers"]:
        path = OUT / "packs" / (paper["paper_id"] + ".json")
        if path.exists():
            pack = read(path)
            if pack["paper"]["pdf_sha256"] != paper["pdf_sha256"]:
                raise ValueError("Resumed paper version changed")
        else:
            pack = adapt(paper, inventory, panels)
            atomic_json(path, pack)
        outputs.append({"paper_id": paper["paper_id"], "path": str(path), "sha256": sha(path)})
    report = {
        "cohort": cohort_path,
        "cohort_sha256": sha(cohort_path),
        "packs": outputs,
        "bindings": {p: sha(p) for p in CODE},
        "status": "prepared",
    }
    atomic_json(BASE / "manifest.json", report)
    return report


def run_region(pack, region, reused, *, allow_requests):
    rid = region["id"]
    target = OUT / "results" / (rid + ".json")
    identity = digest(
        {
            "pdf": pack["paper"]["pdf_sha256"],
            "document": pack["paper"]["document_sha256"],
            "region": region,
            "code": {p: sha(p) for p in CODE},
        }
    )
    if target.exists():
        saved = read(target)
        if saved["input_identity"] != identity:
            raise ValueError("Region implementation/source changed; use a new staging version")
        return saved
    if rid in reused:
        entry = reused[rid]
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Reusable extraction changed")
        saved = {"input_identity": identity, "reused": entry, "result": read(entry["path"])}
        atomic_json(target, saved)
        return saved
    responses = []
    api = None

    def send(payload):
        nonlocal api
        path = OUT / "responses" / (digest([identity, payload]) + ".json")
        if not path.exists():
            if not allow_requests:
                raise FileNotFoundError("Uncached extraction; --run permits bounded Voyager requests")
            if api is None:
                api = Voyager(timeout=180)
            try:
                raw = api.request("chat/completions", payload, gateway_addons="off")
                value = {k: raw.get(k) for k in ("response", "elapsed_ms", "gateway_headers", "replayed")}
            except (RuntimeError, httpx.HTTPError) as error:
                value = {"status": "request_failed", "error_type": type(error).__name__}
            atomic_json(path, value | {"input_identity": identity, "request_sha256": digest(payload)})
        value = read(path)
        responses.append(
            {
                "path": str(path),
                "sha256": sha(path),
                "model": payload["model"],
                "elapsed_ms": value.get("elapsed_ms"),
                "provider_replayed": value.get("replayed"),
            }
        )
        if value.get("status") == "request_failed":
            raise RuntimeError("Saved provider request failure")
        return value

    try:
        if region["docling_ref"].startswith("#/tables/"):
            anchor = next(a for a in pack["anchors"] if a["id"] == region["anchor_ids"][0])
            image = OUT / "images" / (rid + ".png")
            image.parent.mkdir(parents=True, exist_ok=True)
            if not image.exists():
                with pymupdf.open(pack["paper"]["pdf_path"]) as pdf:
                    pdf[anchor["page"] - 1].get_pixmap(
                        clip=pymupdf.Rect(anchor["bbox_pdf_top_left"]), dpi=288
                    ).save(image)
            case = prepare_case(pack, region, image)
            case["paper"] = {"id": pack["paper"]["paper_id"], "title": pack["paper"]["title"]}
            result = run_pipeline(case, send)
            result.setdefault("paper_id", pack["paper"]["paper_id"])
            result.setdefault("cells", [])
        else:
            case = prepare_figure(pack, region)
            if case["disposition"] == "retain_low_priority_non_evidence":
                result = {"status": "excluded_non_evidence", "kind": "other", "attempts": [], "points": []}
            elif case["inventory_subtype"] in {"system_prompt", "evaluation_prompt"}:
                result = {
                    "status": "source_text_only",
                    "kind": "other",
                    "attempts": [],
                    "points": [],
                    "limitations": ["Research prompt images remain untrusted source data."],
                }
            else:
                result = run_bounded(case, send)
                if result.get("series") and case["inventory_subtype"] in NUMERIC_TYPES:
                    points = run_bounded(case, send, metadata=result)
                    result.update({k: v for k, v in points.items() if k not in {"attempts", "status"}})
                    result["numeric_status"] = points.get("status")
                    result["point_attempts"] = points["attempts"]
            result.update(
                region_id=rid,
                paper_id=pack["paper"]["paper_id"],
                source_anchor=case["source_anchor"],
                context_bundle=context_bundle(case),
                image_sha256=case["image_sha256"],
                ocr=case["ocr"],
            )
        result["saved_responses"] = responses
    except (ValueError, KeyError, RuntimeError, FileNotFoundError) as error:
        result = {
            "status": "quarantined",
            "region_id": rid,
            "paper_id": pack["paper"]["paper_id"],
            "failure_type": type(error).__name__,
            "accepted": [],
            "cells": [],
            "saved_responses": responses,
        }
    finally:
        if api is not None:
            api.close()
    saved = {"input_identity": identity, "result": result}
    atomic_json(target, saved)
    return saved


def run(*, allow_requests=False, workers=3):
    manifest = prepare()
    # Historical source-checked three-paper outputs are reused byte-for-byte, not re-inferred.
    _, _, _, _ = inputs()
    reused = {}
    for source in (
        "data/revamp/reliable-tables-v2/metadata-replay.json",
        "data/revamp/figure-ingestion-v1/manifest.json",
        "data/revamp/reliable-tables-v2/sample-run.json",
    ):
        for entry in read(source)["outputs"]:
            result = read(entry["path"])
            if source.endswith("sample-run.json") and result["status"] != "source_checked_candidate":
                continue
            reused[result["region_id"]] = entry
    packs = [read(e["path"]) for e in manifest["packs"]]
    jobs = [(p, r) for p in packs for r in p["regions"]]
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {
            pool.submit(run_region, p, r, reused, allow_requests=allow_requests): r["id"] for p, r in jobs
        }
        for future in as_completed(pending):
            saved = future.result()
            r = saved["result"]
            path = OUT / "results" / (r["region_id"] + ".json")
            results.append(
                {
                    "region_id": r["region_id"],
                    "path": str(path),
                    "sha256": sha(path),
                    "status": r["status"],
                    "reused": bool(saved.get("reused")),
                    "accepted": len(r.get("accepted", [])),
                    "requests": len(r.get("saved_responses", [])),
                }
            )
            print(
                json.dumps(
                    {
                        "region": r["region_id"],
                        "status": r["status"],
                        "done": len(results),
                        "total": len(jobs),
                        "reused": bool(saved.get("reused")),
                    }
                ),
                flush=True,
            )
            atomic_json(
                OUT / "progress.json",
                {"completed": sorted(results, key=lambda e: e["region_id"]), "total": len(jobs)},
            )
    manifest.update(
        status="staged",
        outputs=sorted(results, key=lambda e: e["region_id"]),
        policy={
            "workers": workers,
            "bounded_requests": "at most two per interpretation stage",
            "questions_in_inference": False,
            "chart_numbers": "stored candidates; numerical indexes disabled",
        },
    )
    atomic_json(BASE / "manifest.json", manifest)
    return manifest
