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
