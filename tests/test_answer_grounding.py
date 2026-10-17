import json
from unittest.mock import MagicMock

import pytest

from evidence_planner.answer_scoring import numeric_quote_matches, score_prediction
from evidence_planner.answering import MixedEvidenceAnswerer, resolve_paper_ids
from evidence_planner.grounding import canonical_citations, materialize_quotes, quote_options, validate_draft
from evidence_planner.provider import Voyager

EVIDENCE = [{"id": "p-table0", "paper_id": "p", "body": "Method A: 35.5 percent. Method B: 33.0 percent."}]


def draft():
    return {
        "answer": "A: 35.5%; B: 33.0% [p-table0].",
        "source_ids": ["p-table0"],
        "insufficient": False,
        "support": [{"source_id": "p-table0", "quote": EVIDENCE[0]["body"]}],
        "numerical_findings": [
            {
                "value": "35.5",
                "unit": "percent",
                "condition": "A",
                "source_id": "p-table0",
                "quote": "Method A: 35.5 percent.",
            },
            {
                "value": "33.0",
                "unit": "percent",
                "condition": "B",
                "source_id": "p-table0",
                "quote": "Method B: 33.0 percent.",
            },
        ],
        "calculations": [{"left": 0, "right": 1, "operation": "difference", "label": "A minus B"}],
    }


def test_decimal_difference_and_units_have_source_operands():
    ids, computed = validate_draft(draft(), EVIDENCE)
    assert ids == ["p-table0"]
    assert computed[0]["value"] == "2.5"
    assert computed[0]["unit"] == "percentage points"
    bad = draft()
    bad["numerical_findings"][1]["unit"] = "usd"
    with pytest.raises(ValueError, match="incompatible units"):
        validate_draft(bad, EVIDENCE)


def test_numerical_literal_quotes_do_not_require_duplicate_support_entries():
    prediction = draft()
    prediction["support"] = []
    assert validate_draft(prediction, EVIDENCE)[0] == ["p-table0"]


def test_source_quote_selection_materializes_the_original_text():
    evidence = [dict(EVIDENCE[0], quote_options=quote_options(EVIDENCE[0]))]
    prediction = {"support": [{"source_id": "p-table0", "quote_index": 0}], "numerical_findings": []}
    materialize_quotes(prediction, evidence)
    assert prediction["support"][0]["quote"] == "Method A: 35.5 percent."
    prediction["support"][0]["quote_index"] = -1
    with pytest.raises(ValueError, match="Invalid quote index"):
        materialize_quotes(prediction, evidence)


def test_grouped_source_refs_are_validated_and_canonicalized():
    evidence = [dict(EVIDENCE[0], quote_options=quote_options(EVIDENCE[0]))]
    assert canonical_citations("Value [S0:0, S0:0-1].", {"S0": "p-table0"}, evidence) == "Value [p-table0]."
    for text in ("Value [S9].", "Value [S0:9].", "Value [S0:1-9]."):
        with pytest.raises(ValueError):
            canonical_citations(text, {"S0": "p-table0"}, evidence)


def test_indexed_quote_answer_passes_runtime_checks_and_model_review():
    answerer = object.__new__(MixedEvidenceAnswerer)
    answerer.retrieve = MagicMock(
        return_value={
            "texts": [dict(EVIDENCE[0], content=EVIDENCE[0]["body"])],
            "units": [],
            "visual_readings": {},
            "paper_ids": ["p"],
            "referenced_labels": [],
            "elapsed_ms": 0,
            "trace": [],
        }
    )
    good = draft()
    good["answer"] = good["answer"].replace("p-table0", "S0")
    good["source_ids"] = ["S0"]
    good["support"] = [{"quote_ref": "S0:0"}, {"quote_ref": "S0:1"}]
    for i, f in enumerate(good["numerical_findings"]):
        f.pop("quote")
        f.pop("source_id")
        f["quote_ref"] = f"S0:{i}"

    good["calculations"][0]["left"] = dict(good["numerical_findings"][0])
    good["calculations"][0]["right"] = dict(good["numerical_findings"][1])

    def response(value):
        return {
            "response": {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]}
        }

    api = MagicMock()
    api.chat.side_effect = [response(good), response({"supported": True, "complete": True, "issues": []})]
    result = answerer.answer("Compare A and B", api=api)
    assert result["validation"]["accepted"]
    assert "2.5 percentage points" in result["answer"]
    review_payload = json.loads(api.chat.call_args_list[1].args[0][1]["content"])
    calculation = review_payload["draft"]["calculations"][0]
    assert calculation["left"]["value"] == "35.5"
    assert calculation["right"]["value"] == "33.0"
    assert calculation["value"] == "2.5"


@pytest.mark.parametrize("mutation", ["citation", "quote", "value", "operand"])
def test_bad_support_and_operands_are_rejected(mutation):
    bad = draft()
    if mutation == "citation":
        bad["answer"] += " [invented]"
    elif mutation == "quote":
        bad["support"][0]["quote"] = "Invented source content"
    elif mutation == "value":
        bad["numerical_findings"][0]["value"] = "999"
    else:
        bad["calculations"][0]["right"] = -1
    with pytest.raises(ValueError):
        validate_draft(bad, EVIDENCE)


def test_invalid_citation_never_becomes_a_displayed_factual_answer():
    answerer = object.__new__(MixedEvidenceAnswerer)
    answerer.retrieve = MagicMock(
        return_value={
            "texts": [dict(EVIDENCE[0], content=EVIDENCE[0]["body"])],
            "units": [],
            "visual_readings": {},
            "paper_ids": ["p"],
            "referenced_labels": [],
            "elapsed_ms": 0,
            "trace": [],
        }
    )
    bad = draft()
    bad["answer"] = "The score is 999 [invented]."
    api = MagicMock()
    api.chat.return_value = {
        "response": {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(bad)}}]}
    }
    result = answerer.answer("What is the score?", api=api)
    assert result["insufficient"] and not result["validation"]["accepted"]
    assert "999" not in result["answer"] and "invented" not in result["answer"]
    assert api.chat.call_count == 2


def test_scaled_numbers_are_not_equal_to_their_mantissas():
    target = {"value": "278.5", "unit": "thousands", "absolute_tolerance": "0"}
    assert numeric_quote_matches("278.5K trajectories", target)
    assert numeric_quote_matches("278500 trajectories", target)
    assert not numeric_quote_matches("278.5 trajectories", target)


def test_grading_requires_every_requirement_and_literal_answer_quotes():
    ref = {"required_facts": ["A has 35.5%", "B has 33.0%"], "source_regions": [{"paper_id": "p"}]}
    prediction = dict(draft(), question="Compare A and B")
    judgment = {
        "criteria": [{"id": "fact-0", "satisfied": True, "answer_quote": "A: 35.5%", "reason": "present"}],
        "citations_supported": True,
        "contradictory": False,
    }
    assert not score_prediction(prediction, ref, {}, judgment=judgment, evidence=EVIDENCE)["target_correct"]
    judgment["criteria"].append(
        {"id": "fact-1", "satisfied": True, "answer_quote": "B: 33.0%", "reason": "present"}
    )
    assert score_prediction(prediction, ref, {}, judgment=judgment, evidence=EVIDENCE)["target_correct"]
    judgment["criteria"][1]["answer_quote"] = "B has 999%"
    assert not score_prediction(prediction, ref, {}, judgment=judgment, evidence=EVIDENCE)["target_correct"]
    assert not score_prediction(prediction, ref, {}, evidence=EVIDENCE)["target_correct"]


def test_normal_words_do_not_resolve_to_named_methods():
    papers = {
        "2410.02052v5": {"title": "ExACT: Experimental Agent"},
        "2310.03720v4": {"title": "SteP: Composable Policies"},
    }
    assert resolve_paper_ids("What is the exact average step count?", papers) == []
    assert resolve_paper_ids("What does SteP achieve?", papers) == ["2310.03720v4"]


def test_larger_qwen_structured_calls_disable_implicit_thinking():
    api = object.__new__(Voyager)
    api.request = MagicMock(return_value={})
    api.chat([{"role": "user", "content": "Extract a source fact"}], model="qwen35-122b-a10b")
    assert api.request.call_args.args[1]["reasoning_effort"] == "none"
