"""Resumable, bounded corpus table-role inference and grounded-cell publication.

Only pinned PDFs and raw Docling outputs are inputs. Source-audited fixtures and
reference answers are never read by this pipeline. Every skipped/failed table is
retained in the inventory; numerical values come from cells, not model output.
"""

import argparse
import fcntl
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import httpx

import evidence_planner.corpus_linking as linking
from evidence_planner.datasets import save_dataset
from evidence_planner.provider import Voyager


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def inventory(extractions, papers):
    pinned = {p["paper_id"]: p for p in papers}
    all_tables = []
    for extraction in extractions:
        if extraction["status"] != "complete":
            continue
        document = Path(extraction["output"]) / "document.json"
        raw = json.loads(document.read_text())
        for ti, table in enumerate(raw.get("tables", [])):
            caption = " ".join(linking.captions(raw, table))
            headers = " | ".join(c["text"] for c in table["data"]["table_cells"] if c.get("column_header"))
            numeric = sum(
                linking.measurement(c.get("text", "")) is not None for c in table["data"]["table_cells"]
            )
            candidate = bool(linking.RESULT_CAPTION.search(caption)) and numeric > 0
            source_hash = linking.sha(
                {
                    "pdf": pinned[extraction["paper_id"]]["sha256"],
                    "run": extraction["runid"],
                    "table": table,
                    "caption": caption,
                }
            )
            all_tables.append(
                {
                    "paper_id": extraction["paper_id"],
                    "table_index": ti,
                    "document": str(document),
                    "split": pinned[extraction["paper_id"]]["split"],
                    "source_inventory_sha256": source_hash,
                    "caption": caption,
                    "headers": headers,
                    "numeric_cells": numeric,
                    "rows": table["data"]["num_rows"],
                    "columns": table["data"]["num_cols"],
                    "candidate": candidate,
                    "selection_reason": "result_caption_and_numeric_cells"
                    if candidate
                    else "caption_or_numeric_gate_not_met",
                    "explicit_percent": ("%" in caption + headers),
                }
            )
    # Round robin by paper prevents a large appendix from consuming the bounded
    # first batch. No expected answers or extraction successes affect this order.
    by_paper = defaultdict(list)
    for item in all_tables:
        if item["candidate"]:
            by_paper[item["paper_id"]].append(item)
    for items in by_paper.values():
        items.sort(key=lambda x: (not x["explicit_percent"], x["table_index"]))
    order = []
    for depth in range(max(map(len, by_paper.values()), default=0)):
        for paper in sorted(by_paper):
            if depth < len(by_paper[paper]):
                order.append(by_paper[paper][depth])
    return all_tables, order


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--max-tables", type=int)
    parser.add_argument("--paper", action="append")
    parser.add_argument("--model")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    if args.max_tables is not None and args.max_tables < 1:
        parser.error("--max-tables must be positive")
    model = args.model or ("qwen3-vl-32b" if args.vision else "gemma4-31b-it")
    package = Path(linking.__file__).parent
    verification_code = {
        name: hashlib.sha256((package / name).read_bytes()).hexdigest()
        for name in ("corpus_linking.py", "models.py", "executor.py", "storage.py")
    }
    papers = json.loads(Path("data/corpus/manifest.json").read_text())["papers"]
    extractions = json.loads(Path("artifacts/extraction-corpus.json").read_text())
    tables, selected = inventory(extractions, papers)
    write_json(
        "artifacts/table-inventory-corpus.json",
        {
            "protocol": linking.PROTOCOL,
            "tables": tables,
            "table_count": len(tables),
            "candidate_count": len(selected),
            "candidate_papers": len({t["paper_id"] for t in selected}),
            "qualification": "Caption-based processing inventory, not verified extraction recall or result truth.",
        },
    )
    if args.paper:
        selected = [t for t in selected if t["paper_id"] in args.paper]
    if args.max_tables:
        selected = selected[: args.max_tables]
    print(
        json.dumps(
            {
                "tables": len(tables),
                "selected": len(selected),
                "selected_papers": len({t["paper_id"] for t in selected}),
                "model": model,
            }
        ),
        flush=True,
    )
    if args.inventory_only:
        return
    if not selected:
        raise ValueError("No candidate tables match the requested selection")
    config = {
        "protocol": linking.PROTOCOL,
        "model": model,
        "vision": args.vision,
        "implementation_sha256": hashlib.sha256(Path(linking.__file__).read_bytes()).hexdigest(),
    }
    config_id = linking.sha(config)[:16]
    cache = Path("data/cache/corpus-linking") / config_id
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "generation.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A linking process for this exact configuration is already running") from None
        write_json(cache / "configuration.json", config)
        implementation = Path(linking.__file__).read_bytes()
        if hashlib.sha256(implementation).hexdigest() != config["implementation_sha256"]:
            raise RuntimeError("Linker implementation changed while the run was starting")
        (cache / "linker.py").write_bytes(implementation)
        verification_id = linking.sha(verification_code)[:16]
        verification_snapshot = cache / "verification" / verification_id
        verification_snapshot.mkdir(parents=True, exist_ok=True)
        write_json(verification_snapshot / "manifest.json", verification_code)
        for name in verification_code:
            (verification_snapshot / name).write_bytes((package / name).read_bytes())
        started = perf_counter()
        results = {}
        run_id = linking.sha([config, selected])[:16]
        run_report = cache / "runs" / (run_id + ".json")
        report_file = Path("artifacts/table-linking-corpus.json")

        def run(item):
            source = linking.table_source(item["document"], item["table_index"])
            job_id = linking.sha([config, source["sha256"]])
            target = cache / f"{job_id}.json"
            if target.exists():
                result = json.loads(target.read_text())
                if (
                    result.get("configuration") != config
                    or result.get("source", {}).get("sha256") != source["sha256"]
                ):
                    raise ValueError("Linking cache does not match the requested source/configuration")
                if result["status"] == "complete" or not args.retry_errors:
                    return item, target, result, True
            provider = Voyager(timeout=120)
            try:
                result = linking.link_source(source, provider, model=model, vision=args.vision)
            except (ValueError, RuntimeError, KeyError, IndexError, httpx.HTTPError) as error:
                result = {
                    "status": "failed",
                    "protocol": linking.PROTOCOL,
                    "source": {
                        k: source[k] for k in ("paper_id", "table_index", "source_document", "sha256")
                    },
                    "error_type": type(error).__name__,
                    "error": str(error)
                    if isinstance(error, (ValueError, RuntimeError))
                    else "Source or provider request failed; raw inputs retained",
                }
            finally:
                provider.close()
            result["configuration"] = config
            write_json(target, result)
            return item, target, result, False

        def publish_progress():
            ordered = [
                results[(t["paper_id"], t["table_index"])]
                for t in selected
                if (t["paper_id"], t["table_index"]) in results
            ]
            summary = {
                "configuration": config,
                "selection": "caption-and-numeral candidates, explicit-unit-first round robin per paper",
                "status": "complete" if len(ordered) == len(selected) else "running",
                "publication_status": "pending",
                "selected_tables": len(selected),
                "selected_papers": len({t["paper_id"] for t in selected}),
                "finished_tables": len(ordered),
                "successful_tables": sum(r["status"] == "complete" for r in ordered),
                "failed_tables": sum(r["status"] == "failed" for r in ordered),
                "accepted_cells": sum(r["claims"] for r in ordered),
                "elapsed_ms": (perf_counter() - started) * 1000,
                "results": ordered,
                "qualification": "Automatic model column roles with exact raw-cell grounding. Missing/rejected values and unsupported tables remain explicit; processing all PDFs does not prove structured extraction completeness.",
            }
            write_json(report_file, summary)
            write_json(run_report, summary)
            return summary

        publish_progress()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run, item) for item in selected]
            for future in as_completed(futures):
                item, path, result, replayed = future.result()
                brief = {
                    "paper_id": item["paper_id"],
                    "table_index": item["table_index"],
                    "path": str(path),
                    "status": result["status"],
                    "claims": len(result.get("claims", [])),
                    "rejected": len(result.get("rejected", [])),
                    "stage_replayed": replayed,
                    "inference_source": "stage_cache"
                    if replayed
                    else "provider_cache"
                    if result.get("inference", {}).get("replayed")
                    else "fresh_provider"
                    if result.get("inference")
                    else "failed_or_not_called",
                    "error_type": result.get("error_type"),
                }
                results[item["paper_id"], item["table_index"]] = brief
                publish_progress()
                print(json.dumps(brief), flush=True)
        summary = publish_progress()
        if args.no_build:
            return
        reports = [json.loads(Path(r["path"]).read_text()) for r in summary["results"]]
        rows, entities = linking.dataset_from_reports(reports, papers)
        if not rows:
            print(json.dumps({"published": False, "reason": "No source cells passed all checks"}), flush=True)
            return
        digest = linking.sha(
            {"configuration": config, "rows": [r.model_dump() for r in rows], "entities": entities}
        )[:16]
        target = Path(f"data/indexes/automatic-corpus-{digest}")
        if any(
            hashlib.sha256((package / name).read_bytes()).hexdigest() != digest
            for name, digest in verification_code.items()
        ):
            summary["publication_status"] = "failed_code_changed"
            write_json(report_file, summary)
            write_json(run_report, summary)
            raise RuntimeError(
                "Verification code changed during inference; replay cached roles under one code version"
            )
        checks = linking.publish_dataset(target, rows, entities)
        save_dataset(f"data/generated/automatic-corpus-{digest}.json", rows, entities)
        rejections = Counter(r["reason"] for report in reports for r in report.get("rejected", []))
        publication = {
            "index": str(target),
            "configuration": config,
            "observations": len(rows),
            "papers_with_claims": len({r.paper_id for r in rows}),
            "reporting_groups": len(entities.get("reporting_group", [])),
            "metrics": dict(Counter(r.metric_id for r in rows)),
            "sql_plan_checks": checks,
            "verification_code": verification_code,
            "verification_snapshot": str(verification_snapshot),
            "rejection_reasons": dict(rejections),
            "processed_tables": len(reports),
            "role_reports": str(run_report),
            "dataset_sha256": digest,
            "qualification": "Automatically interpreted source-cell claims with unit/precision/geometry checks. Source-local groups are not verified experimental comparison scopes; cross-source identity/conflict resolution remains unverified.",
        }
        write_json("artifacts/automatic-corpus.json", publication)
        summary.update(publication_status="verified", published_index=str(target), sql_plan_checks=checks)
        write_json(report_file, summary)
        write_json(run_report, summary)
        print(json.dumps(publication, indent=2), flush=True)


if __name__ == "__main__":
    main()
