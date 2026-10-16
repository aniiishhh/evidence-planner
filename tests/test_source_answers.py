import copy
import json
from pathlib import Path

import pytest

from evidence_planner.source_answers import validate_answers

ROOT = Path(__file__).resolve().parents[1]


def bundle():
    base = ROOT / "data/qa/source-qa-v1"

    def read(path):
        return json.loads(path.read_text())

    sources = read(base / "sources.json")["papers"]
    references = read(base / "scoring/answer-references.json")
    # Unit-test fixture only. Actual source-file/quote verification is performed
    # by verify_source_answers.py, so a clean checkout needs no ignored PDFs or
    # Docling outputs merely to run the contract/tampering tests.
    documents = {pid: {} for pid in sources}
    for answer in references["answers"].values():
        for item in answer["source_text"]:
            documents[item["paper_id"]][item["text_ref"]] = {
                "text": item["quote"],
                "prov": [{"page_no": page} for page in item["pages"]],
            }
    return [
        references,
        read(base / "questions.json")["questions"],
        read(base / "scoring/tasks.json")["tasks"],
        sources,
        documents,
    ]


def test_answer_reference_publication_is_complete_with_literal_source_quotes():
    references, *rest = bundle()
    counts = validate_answers(references, *rest)
    assert counts["development"] == 20
    assert counts["evaluation"] == 40
    assert counts["abstain"] == 9
    assert counts["conditioned"] == 2
    assert counts["correct_premise"] == 2
    assert counts["literal_text_evidence"] == 66
    # Original pending-at-freeze registry stays unchanged; new publication is separate.
    assert all(t["reference_status"] == "pending_source_adjudication" for t in rest[1].values())


def test_answer_reference_tampering_does_not_pass_source_binding_validation():
    references, *rest = bundle()
    mutations = [
        lambda a: a.pop("qa-development-001"),
        lambda a: a["qa-development-007"]["source_text"][0].__setitem__("quote", "Invented architecture."),
        lambda a: a["qa-development-007"]["source_text"][0].__setitem__("paper_id", "2310.03720v4"),
        lambda a: a["qa-development-001"]["numerical_targets"][0].__setitem__("value", "NaN"),
        lambda a: a["qa-development-001"]["numerical_targets"][0].__setitem__("absolute_tolerance", "-1"),
        lambda a: a["qa-development-007"].__setitem__("source_text", []),
    ]
    for mutate in mutations:
        changed = copy.deepcopy(references)
        mutate(changed["answers"])
        with pytest.raises(ValueError):
            validate_answers(changed, *rest)
