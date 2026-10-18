import pytest

from evidence_planner.revamp.synthesis import Answer, validate


def answer(text="Model 7B achieved 34.9 percent.", citations=None, quotes=None):
    return Answer(
        sentences=[
            {
                "text": text,
                "citations": citations or ["M1"],
                "quotes": quotes or ["7B: success = 34.9 percent"],
            }
        ],
        limitations=[],
    )


def test_supported_answer_preserves_source_value():
    source = {"M1": {"text": "7B: success = 34.9 percent"}}
    assert validate(answer(), source).sentences


@pytest.mark.parametrize(
    "proposal",
    [
        answer(text="Model 7B achieved 35 percent."),
        answer(text="Model 8B achieved 34.9 percent."),
        answer(citations=["made_up"]),
        answer(quotes=["a quote not in the source"]),
    ],
)
def test_invented_citations_numbers_sizes_and_quotes_are_rejected(proposal):
    with pytest.raises(ValueError):
        validate(proposal, {"M1": {"text": "7B: success = 34.9 percent"}})


def test_quote_delimiters_are_formatting_only():
    source = {"M1": {"text": "7B: success = 34.9 percent"}}
    assert validate(answer(quotes=['"7B: success = 34.9 percent"']), source).sentences
    with pytest.raises(ValueError):
        validate(answer(quotes=['"7B: success = 35 percent"']), source)


def test_writer_schema_restricts_citations_to_packet_aliases():
    import json

    from evidence_planner.revamp.synthesis import synthesize

    class Provider:
        def __init__(self, **kwargs):
            pass

        def close(self):
            pass

        def chat(self, messages, **kwargs):
            support = kwargs["schema"]["$defs"]["Support"]["anyOf"][0]["properties"]
            assert support["source"]["enum"] == ["S1"]
            assert support["span"]["enum"] == ["S1q0"]
            return {
                "replayed": False,
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "sentences": [
                                            {
                                                "text": "The source reports 34.9 percent.",
                                                "supports": [{"source": "S1", "span": "S1q0"}],
                                            }
                                        ],
                                        "limitations": [],
                                    }
                                )
                            }
                        }
                    ]
                },
            }

    result = {
        "evidence": [{"id": "native-record", "text": "Score: 34.9 percent", "source": {}}],
        "measurements": [],
    }
    assert (
        synthesize("What is reported?", result, "g", provider_factory=Provider)["status"]
        == "grounded_candidate"
    )
def test_quote_candidates_are_literal_source_slices():
    from evidence_planner.revamp.synthesis import quote_candidates
    text = "A grounded sentence. A second source sentence.\n" + "word " * 170
    quotes = quote_candidates({"S1": {"text": text}})
    assert "A grounded sentence." in quotes
    assert quotes and all(quote in text and len(quote) <= 600 for quote in quotes)


def test_support_span_cannot_be_attached_to_another_source():
    from evidence_planner.revamp.synthesis import DraftAnswer, resolve_supports
    draft = DraftAnswer.model_validate({"sentences": [{"text": "A fact.", "supports": [{"source": "S1", "span": "S2q0"}]}], "limitations": []})
    with pytest.raises(ValueError, match="does not belong"):
        resolve_supports(draft, {"S1": {"S1q0": "First fact."}, "S2": {"S2q0": "Second fact."}})


def test_condition_context_stays_in_citations_without_flooding_numeric_answer():
    from evidence_planner.revamp.synthesis import render_numerical

    result = {
        "evidence": [{"kind": "join_provenance"},
                     {"id": "context-span", "kind": "condition_context", "text": "A source definition.", "source": {}}],
        "measurements": [{"id": "m1", "row": "Variant", "column": "Score", "value": "12", "unit": "percent", "source": {}}],
        "analytical": None,
    }
    answer = render_numerical(result)
    assert len(answer["sentences"]) == 1
    assert "Variant" in answer["sentences"][0]["text"]
    assert answer["sources"]["S1"]["text"] == "A source definition."
