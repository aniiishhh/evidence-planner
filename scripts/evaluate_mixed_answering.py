"""Evaluate MixedEvidenceAnswerer against frozen source-QA reference sets.

Evaluates predictions on diagnostic v1 questions and fresh v2 validation sets,
comparing exact numerical targets, safe refusal precision, and citation grounding
against baseline text RAG and structured dispatch.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from evidence_planner.answer_scoring import SCORER_VERSION, cited_evidence, judge_prediction, score_prediction
from evidence_planner.answering import ANSWER_MODEL, MixedEvidenceAnswerer
from evidence_planner.grounding import VERIFIER_MODEL
from evidence_planner.provider import Voyager
from evidence_planner.source_references import file_sha


def save_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(p)


def main():
    parser = argparse.ArgumentParser(description="Evaluate MixedEvidenceAnswerer on source-QA questions")
    parser.add_argument("--dataset", default="source-qa-v2", help="Dataset directory under data/qa/")
    parser.add_argument("--split", choices=("development", "evaluation", "all"), default="all")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent answering workers")
    parser.add_argument("--output-prefix", default=None, help="Prefix for outputs")
    parser.add_argument("--question-id", action="append", help="Select specific frozen cases for a targeted recheck")
    parser.add_argument("--rescore", type=Path, help="Grade saved predictions without invoking the answerer")
    args = parser.parse_args()

    root = Path.cwd()
    data_dir = root / "data/qa" / args.dataset
    questions_file = data_dir / "questions.json"
    references_file = data_dir / "scoring/answer-references.json"
    tasks_file = data_dir / "scoring/tasks.json"

    if not questions_file.exists():
        raise FileNotFoundError(f"Missing questions file: {questions_file}")

    all_questions = json.loads(questions_file.read_text())["questions"]
    if args.split == "all":
        questions = all_questions
    else:
        questions = [q for q in all_questions if q.get("split") == args.split]
    if args.question_id:
        selected = set(args.question_id)
        questions = [q for q in questions if q["id"] in selected]
        if selected != {q["id"] for q in questions}:
            raise ValueError("Requested question IDs are absent from this split")

    references = json.loads(references_file.read_text())["answers"] if references_file.exists() else {}
    tasks = json.loads(tasks_file.read_text()).get("tasks", {}) if tasks_file.exists() else {}

    freeze_path = data_dir / "manifest.json"
    if freeze_path.exists():
        freeze = json.loads(freeze_path.read_text())
        for key, path in [
            ("questions_sha256", questions_file),
            ("tasks_sha256", tasks_file),
            ("references_sha256", references_file),
            ("sources_sha256", data_dir / "sources.json"),
        ]:
            if key not in freeze or file_sha(path) != freeze[key]:
                raise ValueError(f"Freeze mismatch or unsupported freeze protocol: {key}")
        for source in json.loads((data_dir / "sources.json").read_text())["papers"].values():
            if file_sha(root / source["pdf_path"]) != source["pdf_sha256"]:
                raise ValueError("Frozen source PDF changed")
    elif args.dataset == "source-qa-v1":
        from evidence_planner.source_answers import verify_answer_bundle

        freeze = verify_answer_bundle(root)
    else:
        raise ValueError("Missing freeze manifest")
    errata = root / "data/qa/reference-corrections-v3.json"
    errata_sha = None
    if errata.exists():
        corrections = json.loads(errata.read_text())
        if corrections["dataset"] == args.dataset:
            if file_sha(references_file) != corrections["original_references_sha256"]:
                raise ValueError("Erratum does not bind the original references")
            references.update(corrections["corrections"])
            errata_sha = file_sha(errata)
    if not questions:
        raise ValueError("No questions in requested split")
    # New scoring and inference never overwrite the historical permissive run.
    output_dir = root / "artifacts" / f"{args.dataset}-mixed-v3"
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix or args.split
    pred_path = output_dir / f"predictions_{prefix}.json"

    import hashlib

    code_files = sorted((root / "src/evidence_planner").glob("*.py")) + [Path(__file__)]
    code_sha = hashlib.sha256(b"".join(p.read_bytes() for p in code_files)).hexdigest()
    descriptors = {
        name: json.loads((root / f"artifacts/{name}.json").read_text())["index"]
        for name in ("semantic-corpus", "evidence-units-corpus")
    }
    binding = {
        "selected_question_ids": sorted(args.question_id) if args.question_id else None,
        "reference_errata_sha256": errata_sha,
        "freeze": freeze,
        "code_sha256": code_sha,
        "scorer": SCORER_VERSION,
        "indexes": {k: file_sha(root / v / "manifest.json") for k, v in descriptors.items()},
        "calibrations": {
            k: file_sha(
                root
                / "artifacts/mixed-planner"
                / (json.loads((root / v / "manifest.json").read_text())["sha256"] + ".json")
            )
            for k, v in descriptors.items()
        },
        "rescore_input": file_sha(args.rescore) if args.rescore else None,
        "synthesis_model": ANSWER_MODEL,
        "verification_model": VERIFIER_MODEL,
        "judge_model": "qwen36-35b-a3b",
    }
    report = json.loads(pred_path.read_text()) if pred_path.exists() else {"binding": binding, "results": []}
    if report.get("binding") != binding:
        raise ValueError("Resume binding changed; use a new --output-prefix")
    done_ids = {r["question_id"] for r in report["results"] if r.get("status") == "completed"}
    report["results"] = [r for r in report["results"] if r["question_id"] in done_ids]
    saved = (
        {r["question_id"]: r for r in json.loads(args.rescore.read_text())["results"]} if args.rescore else {}
    )
    answerer = MixedEvidenceAnswerer.from_workspace(root)
    records = {r["id"]: r for store in (answerer.unit_store, answerer.text_store) for r in store.records}

    print(f"Loaded {len(questions)} questions for split='{args.split}' from {args.dataset}")
    print(f"Already completed: {len(done_ids)}")

    def run_one(q):
        t0 = perf_counter()
        api = Voyager(timeout=120)
        try:
            if args.rescore:
                ans = saved[q["id"]]
                if ans.get("question") != q["question"]:
                    raise ValueError("Saved question differs from frozen input")
            else:
                ans = answerer.answer(q["question"], paper_ids=q.get("paper_ids"), api=api)
            q_id = q["id"]
            ref = references.get(q_id, {})
            task_meta = tasks.get(q_id, {})
            evidence = cited_evidence(ans, records)
            judgment = judge_prediction(api, dict(ans, question=q["question"]), ref, evidence)
            score = score_prediction(ans, ref, task_meta, judgment=judgment, evidence=evidence)

            row = {
                "question_id": q_id,
                "split": q.get("split"),
                "category": task_meta.get("category", "unknown"),
                "question": q["question"],
                "paper_ids": q.get("paper_ids"),
                "answer": ans.get("answer"),
                "findings": ans.get("findings") or ans.get("numerical_findings"),
                "retrieval": ans.get("retrieval"),
                "validation": ans.get("validation"),
                "support": ans.get("support"),
                "source_evidence": evidence,
                "calculations": ans.get("calculations"),
                "source_ids": ans.get("source_ids", []),
                "insufficient": ans.get("insufficient", False),
                "elapsed_ms": ans.get("elapsed_ms", (perf_counter() - t0) * 1000),
                "score": score,
                "status": "completed",
            }
            return row
        except Exception as exc:
            return {
                "question_id": q["id"],
                "split": q.get("split"),
                "status": "failed",
                "error": str(exc),
                "error_type": type(exc).__name__,
            }
        finally:
            api.close()

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, q): q for q in questions if q["id"] not in done_ids}
            for fut in as_completed(futures):
                row = fut.result()
                report["results"].append(row)
                report["results"].sort(key=lambda r: r["question_id"])
                save_json(pred_path, report)
                status = row.get("status")
                target_ok = row.get("score", {}).get("target_correct", False)
                print(
                    f"[{len(report['results'])}/{len(questions)}] {row['question_id']} "
                    f"status={status} correct={target_ok} elapsed={row.get('elapsed_ms', 0):.0f}ms",
                    flush=True,
                )
    finally:
        answerer.close()

    # Generate summary stats
    completed = [r for r in report["results"] if r.get("status") == "completed"]
    total = len(questions)
    correct_count = sum(1 for r in completed if r.get("score", {}).get("target_correct", False))

    by_category = {}
    for q in questions:
        r = next((r for r in completed if r["question_id"] == q["id"]), {})
        cat = tasks.get(q["id"], {}).get("category", "unknown")
        stats = by_category.setdefault(cat, {"total": 0, "correct": 0})
        stats["total"] += 1
        if r.get("score", {}).get("target_correct", False):
            stats["correct"] += 1

    summary = {
        "protocol": SCORER_VERSION,
        "binding": binding,
        "qualification": "Complete-answer model-assisted review, not independent human gold. Failed requests count in the denominator.",
        "failed_requests": total - len(completed),
        "dataset": args.dataset,
        "split": args.split,
        "total_evaluated": total,
        "target_correct": correct_count,
        "accuracy": (correct_count / total) if total else 0.0,
        "by_category": by_category,
        "predictions_file": str(pred_path),
    }

    summary_file = root / "docs/results" / f"mixed-evidence-v3-{args.dataset}-{prefix}.json"
    save_json(summary_file, summary)
    print("\n" + "=" * 60)
    print(f"EVALUATION SUMMARY for {args.dataset} ({args.split}):")
    print(json.dumps(summary, indent=2))
    print("=" * 60)


if __name__ == "__main__":
    main()
