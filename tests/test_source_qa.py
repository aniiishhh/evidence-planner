import hashlib
import json
from pathlib import Path

import pytest

from evidence_planner.source_qa import model_input, validate_questions
from evidence_planner.storage import dumps


def test_frozen_sixty_questions_are_disjoint_and_keep_scoring_data_outside_prompts():
    root = Path(__file__).resolve().parents[1]
    questions = json.loads((root / "data/qa/source-qa-v1/questions.json").read_text())["questions"]
    tasks = json.loads((root / "data/qa/source-qa-v1/scoring/tasks.json").read_text())["tasks"]
    papers = {
        p["paper_id"]: p for p in json.loads((root / "data/corpus/manifest.json").read_text())["papers"]
    }
    protocol = json.loads((root / "docs/evaluation/source-qa-protocol-v1.json").read_text())
    assert len(validate_questions(questions, tasks, papers)) == 60
    assert hashlib.sha256(dumps(questions)).hexdigest() == protocol["question_sha256"]
    assert hashlib.sha256(dumps(tasks)).hexdigest() == protocol["scoring_registry_sha256"]
    for q in questions:
        payload = model_input(q, papers)
        assert set(payload) == {"question", "papers"}
        assert all(set(p) == {"paper_id", "title"} for p in payload["papers"])
        assert q["id"] not in json.dumps(payload)
        assert tasks[q["id"]]["reference_status"] == "pending_source_adjudication"
    with pytest.raises(ValueError):
        model_input(dict(questions[0], expected_answer="must not leak"), papers)
    changed = [dict(q) for q in questions]
    changed[0]["paper_ids"] = questions[-1]["paper_ids"]
    with pytest.raises(ValueError, match="paper split"):
        validate_questions(changed, tasks, papers)
