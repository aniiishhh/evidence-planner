import copy
import json
import sys
from collections import Counter
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence_planner.revamp.chart_metadata import structural_request
from scripts.build_final_demo_workload import write_output


WORKLOAD_PATH = ROOT / "data/revamp/corpus-v1/qa/final-demo-v1.json"


def test_final_demo_workload_contract():
    document = json.loads(WORKLOAD_PATH.read_text())
    questions = document["questions"]
    assert document["status"] in {"candidate", "frozen"}
    assert Counter(question["category"] for question in questions) == {
        "numerical": 30,
        "chart": 25,
        "semantic": 25,
    }

    numerical = [question for question in questions if question["category"] == "numerical"]
    direct = [question for question in numerical if question["id"].startswith("FD-N-DIR-")]
    linked = [question for question in numerical if question["subcategory"] == "semantic_linked_measurement"]
    assert len(direct) == 14
    assert len(linked) == 8
    assert Counter(question["provenance"]["source_scope"] for question in linked) == {
        "paper": 4,
        "corpus": 4,
    }
    assert not {"2410.02052v5:numeric", "2506.02865v2:numeric"}.intersection(
        question["source_id"] for question in direct
    )

    autoweb = next(question for question in linked if question["source_id"] == "ROUTE-NL-09")
    assert autoweb["provenance"]["linked_numeric_workload_id"] == "RDEV-007"
    assert autoweb["reference"]["source_excerpts"][0]["source_span"]["id"] == (
        "source_text:2602.14296v1:paragraph:#/texts/174@0:712"
    )
    assert "0.04 USD per trajectory" in autoweb["reference"]["answer"]
    assert "272.17 USD" in autoweb["reference"]["answer"]
    assert "447.37 USD" in autoweb["reference"]["answer"]

    broad_outcomes = next(
        question for question in linked if question["source_id"] == "CORPUS-LINKED-BENCHMARK-OUTCOMES"
    )
    assert len(broad_outcomes["reference"]["examples"]) == 3
    assert {example["task_id"] for example in broad_outcomes["reference"]["examples"]} == {
        "2506.02865v2:numeric",
        "2604.13318v2:numeric",
        "2610.06829v1:numeric",
    }
    assert "Keep each paper's result separate" in broad_outcomes["question"]

    charts = [question for question in questions if question["category"] == "chart"]
    assert Counter(question["evidence_mode"] for question in charts) == {
        "image": 17,
        "metadata": 8,
    }
    for question in charts:
        assert question["evidence_mode"] in {"image", "metadata"}
        if question["evidence_mode"] == "metadata":
            assert structural_request(question["question"]), question["question"]
            assert "metadata" not in question["question"].lower()
            assert question["reference"]["source_record_id"]
            assert question["reference"]["source_record_sha256"]

    assert len(document["runtime_catalog"]) == 80
    allowed_runtime_fields = {"id", "category", "question", "subcategory", "evidence_mode"}
    for question in document["runtime_catalog"]:
        assert set(question) == allowed_runtime_fields
        assert not {"answer", "expected", "reference", "source", "route"}.intersection(question)


def test_freeze_is_explicit_immutable_and_preserves_outcomes(tmp_path):
    candidate = {
        "protocol": "final-demo-v1",
        "status": "candidate",
        "policy": {"qualification": "curated"},
        "counts": {"numerical": 30, "chart": 25, "semantic": 25},
        "source_manifest": {"source": {"sha256": "abc"}},
        "runtime_catalog": [{"id": "q1", "question": "Question"}],
        "questions": [{"id": "q1", "reference": {"answer": "answer"}}],
    }
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(candidate))
    assert write_output(path, candidate, freeze=True) == "froze_candidate"

    frozen = json.loads(path.read_text())
    assert frozen["status"] == "frozen"
    assert frozen["frozen_candidate_sha256"]
    frozen["outcomes"] = [{"id": "q1", "grade": "partial"}]
    path.write_text(json.dumps(frozen))
    before = path.read_bytes()
    assert write_output(path, candidate) == "preserved_frozen"
    assert path.read_bytes() == before

    changed = copy.deepcopy(candidate)
    changed["questions"][0]["reference"]["answer"] = "changed"
    with pytest.raises(ValueError, match="differs from the frozen artifact"):
        write_output(path, changed)
    assert path.read_bytes() == before
