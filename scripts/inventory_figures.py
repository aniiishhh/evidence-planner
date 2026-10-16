"""Inventory every detected figure; describe a metadata-selected bounded cohort."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

from evidence_planner.figures import FIGURE_PROMPT, FIGURE_PROTOCOL, describe_figure, inventory
from evidence_planner.provider import Voyager
from evidence_planner.storage import dumps
from evidence_planner.text_indexing import atomic_json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select(records, *, split, limit, per_paper):
    by_paper = defaultdict(list)
    for record in records:
        if record["split"] != split or record["status"] != "crops_available":
            continue
        area = max(
            r["transform"]["pixel_size"][0] * r["transform"]["pixel_size"][1] for r in record["regions"]
        )
        if area < 20000:
            continue
        priority = (
            0
            if "chart" in record["caption_candidates"]
            else 1
            if "diagram" in record["caption_candidates"]
            else 2
        )
        by_paper[record["paper_id"]].append((priority, -area, record["id"], record))
    for paper in by_paper:
        by_paper[paper].sort(key=lambda item: item[:3])
    papers = sorted(by_paper)
    random.Random(51071).shuffle(papers)
    selected = []
    for offset in range(per_paper):
        for paper in papers:
            if len(by_paper[paper]) > offset:
                selected.append(by_paper[paper][offset][3])
    return selected[:limit]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--split", choices=["development", "evaluation"], default="development")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--per-paper", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--model", default="qwen3-vl-32b")
    parser.add_argument(
        "--ids-file", help="Frozen object with an ids list; annotate exactly those inputs in order"
    )
    args = parser.parse_args()
    if not (1 <= args.workers <= 2 and 1 <= args.limit <= 200 and 1 <= args.per_paper <= 4):
        raise ValueError("Use 1–2 workers, limit 1–200 and 1–4 regions per paper")
    extractions = json.loads(Path("artifacts/extraction-corpus.json").read_text())
    papers = {p["paper_id"]: p for p in json.loads(Path("data/corpus/manifest.json").read_text())["papers"]}
    for paper in papers.values():
        if sha(paper["pdf_path"]) != paper["sha256"]:
            raise ValueError("Pinned PDF changed")
    records = inventory(extractions, papers)
    report = {
        "protocol": FIGURE_PROTOCOL,
        "extraction_manifest_sha256": sha("artifacts/extraction-corpus.json"),
        "corpus_manifest_sha256": sha("data/corpus/manifest.json"),
        "counts": dict(Counter(r["detection_kind"] for r in records)),
        "caption_candidate_counts": dict(Counter(k for r in records for k in r["caption_candidates"])),
        "missing_crops": [r["id"] for r in records if r["status"] != "crops_available"],
        "figures": records,
        "qualification": "Docling-detected picture regions plus table detections with figure-like captions. Caption keywords are overlapping discovery hints, not verified visual classes or true detection recall. Includes all detected pictures and unsupported/tiny crops.",
    }
    atomic_json("artifacts/figure-inventory-corpus.json", report)
    atomic_json("docs/results/figure-inventory-v1.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "figures"}), flush=True)
    if not args.describe:
        return
    if args.split == "evaluation":
        frozen = json.loads(Path("docs/evaluation/figure-description-protocol-v1.json").read_text())
        if args.model != frozen["selected_model"] or any(
            sha(p) != v for p, v in frozen["implementation_sha256"].items()
        ):
            raise ValueError(
                "Evaluation figure descriptions require the development-frozen model/implementation"
            )
        if not args.ids_file or sha(args.ids_file) != frozen["evaluation_input_sha256"]:
            raise ValueError("Use the exact frozen evaluation image list")
    if args.ids_file:
        ids = json.loads(Path(args.ids_file).read_text())["ids"]
        if len(ids) > args.limit:
            raise ValueError("Frozen inputs exceed the explicit request limit")
        index = {r["id"]: r for r in records}
        if len(set(ids)) != len(ids) or any(
            oid not in index or index[oid]["split"] != args.split for oid in ids
        ):
            raise ValueError("Frozen input IDs are duplicated, missing or cross the declared split")
        selected = [index[oid] for oid in ids]
    else:
        selected = select(records, split=args.split, limit=args.limit, per_paper=args.per_paper)
    configuration = {
        "protocol": FIGURE_PROTOCOL,
        "model": args.model,
        "prompt_sha256": hashlib.sha256(FIGURE_PROMPT.encode()).hexdigest(),
        "implementation_sha256": sha("src/evidence_planner/figures.py"),
        "gateway_addons": "off",
    }
    generation = hashlib.sha256(dumps(configuration)).hexdigest()[:16]
    folder = Path("data/cache/figure-descriptions") / generation
    folder.mkdir(parents=True, exist_ok=True)
    selection = {
        "split": args.split,
        "limit": args.limit,
        "per_paper": args.per_paper,
        "rule": "Seeded paper round robin (51071); chart-caption candidates before diagrams/other; larger crops first within a priority; skip area under 20K pixels. Selection never uses model outcomes.",
        "ids": [r["id"] for r in selected],
    }
    if args.ids_file:
        selection.update(
            input_file=args.ids_file,
            input_file_sha256=sha(args.ids_file),
            rule="Exact frozen input list, no QA outcomes or question/answer text used",
        )
    run_id = hashlib.sha256(dumps(selection)).hexdigest()[:16]
    destination = folder / f"run-{run_id}.json"
    state = {
        "status": "running",
        "configuration": configuration,
        "selection": selection,
        "inventory_sha256": sha("artifacts/figure-inventory-corpus.json"),
        "results": [],
    }

    def process(record):
        target = folder / f"{record['id']}-{record['sha256'][:12]}.json"
        if target.exists():
            cached = json.loads(target.read_text())
            if cached["source_sha256"] != record["sha256"]:
                raise ValueError("Source description cache mismatch")
            return cached
        api = Voyager(timeout=120)
        try:
            result = {"status": "complete", **describe_figure(record, api, model=args.model)}
        except (ValueError, RuntimeError, httpx.HTTPError) as error:
            result = {
                "status": "failed",
                "source_id": record["id"],
                "source_sha256": record["sha256"],
                "error_type": type(error).__name__,
                "qualification": "Model/request/validation failure preserved; no substitute label.",
            }
        finally:
            api.close()
        atomic_json(target, result)
        return result

    completed = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, record): record["id"] for record in selected}
        for future in as_completed(futures):
            completed[futures[future]] = future.result()
            state["results"] = [completed[r["id"]] for r in selected if r["id"] in completed]
            atomic_json(destination, state)
            print(
                json.dumps(
                    {
                        "split": args.split,
                        "done": len(completed),
                        "total": len(selected),
                        "last_status": completed[futures[future]]["status"],
                    }
                ),
                flush=True,
            )
    state["status"] = (
        "complete_with_failures" if any(r["status"] != "complete" for r in state["results"]) else "complete"
    )
    state["classification_counts"] = dict(
        Counter(r["description"]["kind"] for r in state["results"] if r["status"] == "complete")
    )
    atomic_json(destination, state)
    atomic_json(f"artifacts/figure-descriptions-{args.split}.json", dict(state, run=str(destination)))
    atomic_json(f"docs/results/figure-descriptions-{args.split}-v1.json", state)
    atomic_json(f"docs/results/figure-descriptions-{args.split}-{args.model}-v1.json", state)
    atomic_json(f"docs/results/figure-descriptions-{args.split}-{args.model}-{run_id}-v1.json", state)
    print(
        json.dumps(
            {
                "status": state["status"],
                "classifications": state["classification_counts"],
                "run": str(destination),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
