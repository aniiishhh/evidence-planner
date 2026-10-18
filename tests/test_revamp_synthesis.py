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
            cites = kwargs["schema"]["$defs"]["Sentence"]["properties"]["citations"]
            assert cites["items"]["enum"] == ["S1"]
            assert cites["minItems"] == 1 and "uniqueItems" not in cites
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
                                                "citations": ["S1"],
                                                "quotes": ["34.9 percent"],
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
