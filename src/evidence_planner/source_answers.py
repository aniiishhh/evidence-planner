"""Validate scoring-only answer references against immutable source bindings."""

import json
from collections import Counter
from pathlib import Path

from .source_references import file_sha, number


def validate_answers(references, questions, tasks, sources, documents):
    answers = references["answers"]
    if set(answers) != {q["id"] for q in questions}:
        raise ValueError("Answer references must cover exactly the frozen questions")
    counts = Counter()
    for q in questions:
        a = answers[q["id"]]
        if a["reference_status"] != "source_annotated":
            raise ValueError("Unfinished source reference")
        if a["answer_kind"] not in {"answer", "conditioned", "correct_premise", "abstain"}:
            raise ValueError("Unknown answer kind")
        if not a["expected_answer"].strip() or not a["required_facts"]:
            raise ValueError("Reference must declare answer and scoring criteria")
        if a["source_regions"] != tasks[q["id"]]["source_regions"]:
            raise ValueError("Frozen question region binding changed")
        if not a["source_regions"] and not a["source_text"]:
            raise ValueError("Source reference has no evidence locator")
        if tasks[q["id"]]["category"] in {"semantic", "hybrid"} and not a["source_text"]:
            raise ValueError("Semantic condition requires literal method evidence")
        if tasks[q["id"]]["category"] in {"numerical", "chart", "hybrid"} and not a["numerical_targets"]:
            raise ValueError("Numerical answer requires declared scoring targets")
        for target in a["numerical_targets"]:
            number(target["value"])
            if number(target["absolute_tolerance"]) < 0 or not target["condition"]:
                raise ValueError("Invalid numerical scoring tolerance/condition")
            counts["numerical_targets"] += 1
        for evidence in a["source_text"]:
            pid = evidence["paper_id"]
            if pid not in q["paper_ids"]:
                raise ValueError("Reference cites an undeclared paper")
            source = sources[pid]
            if (
                evidence["document"] != source["document"]
                or evidence["document_sha256"] != source["document_sha256"]
            ):
                raise ValueError("Method evidence source binding changed")
            text = documents[pid][evidence["text_ref"]]
            if evidence["quote"] != text["text"]:
                raise ValueError("Method reference quote is not literal source text")
            if evidence["pages"] != sorted({p["page_no"] for p in text.get("prov", [])}):
                raise ValueError("Method reference page binding changed")
            counts["literal_text_evidence"] += 1
        counts[q["split"]] += 1
        counts[a["answer_kind"]] += 1
    return dict(counts)


def verify_answer_bundle(root):
    root = Path(root)
    base = root / "data/qa/source-qa-v1"

    def read(path):
        return json.loads(path.read_text())

    questions = read(base / "questions.json")["questions"]
    tasks = read(base / "scoring/tasks.json")["tasks"]
    sources = read(base / "sources.json")["papers"]
    references = read(base / "scoring/answer-references.json")
    documents, checked = {}, {}

    def check(path, sha):
        if path in checked and checked[path] != sha:
            raise ValueError("Conflicting reference source hashes")
        if path not in checked:
            if file_sha(root / path) != sha:
                raise ValueError(f"Reference source hash mismatch: {path}")
            checked[path] = sha

    for pid, source in sources.items():
        check(source["pdf_path"], source["pdf_sha256"])
        check(source["document"], source["document_sha256"])
        documents[pid] = {t["self_ref"]: t for t in read(root / source["document"])["texts"]}
    for a in references["answers"].values():
        for region in a["source_regions"]:
            for crop in region["regions"]:
                check(crop["crop"], crop["image_sha256"])
    return {
        "protocol": references["protocol"],
        "counts": validate_answers(references, questions, tasks, sources, documents),
        "verified_source_files": len(checked),
        "answer_references_sha256": file_sha(base / "scoring/answer-references.json"),
        "question_file_sha256": file_sha(base / "questions.json"),
        "task_registry_sha256": file_sha(base / "scoring/tasks.json"),
        "qualification": "Source-bound Codex answer annotations, not independent human gold. File/quote/shape validation does not establish semantic truth or answer accuracy. No final held-out predictions have run.",
    }
