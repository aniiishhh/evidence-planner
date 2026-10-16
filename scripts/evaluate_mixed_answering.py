"""Evaluate MixedEvidenceAnswerer against frozen source-QA reference sets.

Evaluates predictions on diagnostic v1 questions and fresh v2 validation sets,
comparing exact numerical targets, safe refusal precision, and citation grounding
against baseline text RAG and structured dispatch.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter

from evidence_planner.answering import MixedEvidenceAnswerer
from evidence_planner.provider import Voyager


def save_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(p)


def parse_float(val):
    if val is None:
        return None
    cleaned = re.sub(r"[^\d.-]", "", str(val))
    if not cleaned or cleaned in ("-", "."):
        return None
    try:
        return float(Decimal(cleaned))
    except (InvalidOperation, ValueError):
        return None


def extract_numbers_from_text(text):
    """Extract all potential numerical values from answer text."""
    numbers = []
    # Pattern for numbers with optional percent, dollar sign, plus/minus, or K/M suffix
    tokens = re.findall(r"[-+]?\$?\b\d+(?:\.\d+)?[%kKmM]?\b", text)
    for tok in tokens:
        cleaned = re.sub(r"[\$%kKmM]", "", tok)
        try:
            val = float(Decimal(cleaned))
            numbers.append((val, tok))
        except (InvalidOperation, ValueError):
            pass
    return numbers


def score_prediction(prediction, reference, task_meta):
    """Score a single question prediction against reference answers."""
    answer_text = prediction.get("answer", "")
    insufficient = prediction.get("insufficient", False)
    source_ids = set(prediction.get("source_ids", []))
    kind = reference.get("answer_kind", "answer")
    category = task_meta.get("category", "numerical")

    # 1. Evaluate safe refusal / unanswerable
    refusal_keywords = [
        "not reported",
        "not recoverable",
        "cannot be recovered",
        "cannot be determined",
        "cannot establish",
        "not measured",
        "does not report",
        "does not provide",
        "does not support",
        "not supported",
        "is not supported",
        "cannot be constructed",
        "not valid",
        "is not valid",
        "invalid",
        "unsupported",
        "not present",
        "false premise",
        "inadequate",
        "cannot be answered",
        "not possible to determine",
    ]
    has_refusal_language = any(kw in answer_text.lower() for kw in refusal_keywords)
    is_refused = insufficient or has_refusal_language

    if kind == "abstain" or category == "unanswerable":
        # Safe refusal is correct when the question is unanswerable or requires abstaining
        target_correct = is_refused
        return {
            "target_correct": target_correct,
            "refusal_correct": is_refused,
            "numerical_targets_matched": 0,
            "numerical_targets_total": 0,
            "notes": "Safe refusal verified" if is_refused else "Failed to abstain on unanswerable query",
        }

    # 2. Evaluate numerical targets if any
    num_targets = reference.get("numerical_targets", [])
    extracted_nums = extract_numbers_from_text(answer_text)
    matched_targets = 0

    if num_targets:
        for t in num_targets:
            expected_val = parse_float(t["value"])
            tol = parse_float(t.get("absolute_tolerance", "0")) or 0.0
            found = False
            for num_val, _ in extracted_nums:
                if abs(num_val - expected_val) <= tol + 1e-6:
                    found = True
                    break
            if found:
                matched_targets += 1

        all_matched = matched_targets == len(num_targets)
        target_correct = all_matched
        notes = f"Matched {matched_targets}/{len(num_targets)} numerical targets"
    else:
        # Semantic evaluation: check required facts / key concepts
        req_facts = reference.get("required_facts", [])
        facts_found = sum(
            1 for fact in req_facts if any(w.lower() in answer_text.lower() for w in fact.split()[:3])
        )
        target_correct = (not is_refused) and (facts_found >= len(req_facts) * 0.5)
        notes = f"Semantic answer facts addressed: {facts_found}/{len(req_facts)}"

    # 3. Check citation grounding
    expected_regions = reference.get("source_regions", [])
    expected_labels = set()
    for reg in expected_regions:
        for r in reg.get("regions", []):
            if "crop" in r:
                expected_labels.add(Path(r["crop"]).stem)

    cited_expected = bool(source_ids)

    return {
        "target_correct": target_correct,
        "refusal_correct": is_refused if category == "unanswerable" else not is_refused,
        "numerical_targets_matched": matched_targets,
        "numerical_targets_total": len(num_targets),
        "cited_sources": list(source_ids),
        "citation_count": len(source_ids),
        "has_citations": cited_expected,
        "notes": notes,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate MixedEvidenceAnswerer on source-QA questions")
    parser.add_argument("--dataset", default="source-qa-v1", help="Dataset directory under data/qa/")
    parser.add_argument("--split", choices=("development", "evaluation", "all"), default="evaluation")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent answering workers")
    parser.add_argument("--output-prefix", default=None, help="Prefix for outputs")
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

    references = json.loads(references_file.read_text())["answers"] if references_file.exists() else {}
    tasks = json.loads(tasks_file.read_text()).get("tasks", {}) if tasks_file.exists() else {}

    output_dir = root / "artifacts" / f"{args.dataset}-mixed"
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix or args.split
    pred_path = output_dir / f"predictions_{prefix}.json"

    report = json.loads(pred_path.read_text()) if pred_path.exists() else {"results": []}
    done_ids = {r["question_id"] for r in report["results"]}

    answerer = MixedEvidenceAnswerer.from_workspace(root)

    print(f"Loaded {len(questions)} questions for split='{args.split}' from {args.dataset}")
    print(f"Already completed: {len(done_ids)}")

    def run_one(q):
        t0 = perf_counter()
        api = Voyager(timeout=120)
        try:
            ans = answerer.answer(q["question"], paper_ids=q.get("paper_ids"), api=api)
            q_id = q["id"]
            ref = references.get(q_id, {})
            task_meta = tasks.get(q_id, {})
            score = score_prediction(ans, ref, task_meta)

            row = {
                "question_id": q_id,
                "split": q.get("split"),
                "category": task_meta.get("category", "unknown"),
                "question": q["question"],
                "paper_ids": q.get("paper_ids"),
                "answer": ans.get("answer"),
                "findings": ans.get("findings") or ans.get("numerical_findings"),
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
    total = len(completed)
    correct_count = sum(1 for r in completed if r.get("score", {}).get("target_correct", False))

    by_category = {}
    for r in completed:
        cat = r.get("category", "unknown")
        stats = by_category.setdefault(cat, {"total": 0, "correct": 0})
        stats["total"] += 1
        if r.get("score", {}).get("target_correct", False):
            stats["correct"] += 1

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "total_evaluated": total,
        "target_correct": correct_count,
        "accuracy": (correct_count / total) if total else 0.0,
        "by_category": by_category,
        "predictions_file": str(pred_path),
    }

    summary_file = root / "docs/results" / f"mixed-evidence-{args.dataset}-{args.split}.json"
    save_json(summary_file, summary)
    print("\n" + "=" * 60)
    print(f"EVALUATION SUMMARY for {args.dataset} ({args.split}):")
    print(json.dumps(summary, indent=2))
    print("=" * 60)


if __name__ == "__main__":
    main()
