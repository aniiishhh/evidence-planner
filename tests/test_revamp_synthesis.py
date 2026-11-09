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


@pytest.mark.parametrize('reference', ['Figure 4', 'Fig. 4', 'Figure 4(a)'])
def test_source_caption_authorizes_a_figure_identifier_but_not_new_values(reference):
    source = {'M1': {'text': 'The distribution has a long right tail.',
                     'source': {'caption': 'Figure 4: Token usage distributions.'}}}
    proposal = answer(text=reference + ' shows a long right tail.', quotes=['The distribution has a long right tail.'])
    assert validate(proposal, source).sentences
    with pytest.raises(ValueError, match='numerical token'):
        validate(answer(text=reference + ' reports a score of 4.', quotes=proposal.sentences[0].quotes), source)
    with pytest.raises(ValueError, match='Figure reference'):
        validate(answer(text='Figure 9 shows a long right tail.', quotes=proposal.sentences[0].quotes), source)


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


def test_table_identifier_in_caption_does_not_reject_supported_linked_measurements():
    sources = {'M1': {'text': 'WALT: Gitlab success = 57.0 percent',
                      'source': {'caption': 'Table 1. WebArena success rates.'}}}
    proposal = answer(text='In Table 1, WALT achieves 57.0 percent on Gitlab.',
                      quotes=['WALT: Gitlab success = 57.0 percent'])
    assert validate(proposal, sources).sentences
    with pytest.raises(ValueError, match='numerical token'):
        validate(answer(text='Table 1 reports a success rate of 1 percent.',
                        quotes=proposal.sentences[0].quotes), sources)
    with pytest.raises(ValueError, match='Table reference'):
        validate(answer(text='Table 9 reports 57.0 percent.', quotes=proposal.sentences[0].quotes), sources)
    with pytest.raises(ValueError, match='Figure reference'):
        validate(answer(text='Figure 1 reports 57.0 percent.', quotes=proposal.sentences[0].quotes), sources)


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


def test_hybrid_writer_packet_keeps_measurements_linked_to_retrieved_rows_and_reports_omissions():
    from evidence_planner.revamp.synthesis import bounded_synthesis_sources, packet

    source = {"paper_id": "paper-a", "region_id": "region:table", "caption": "Construction costs."}
    evidence = [{"id": f"row-{i}", "kind": "table_row", "score": 1 - i / 100,
                 "text": f"Paper A\nTable row: Domain {i}\nCost Web: $1.00\nTotal Cost: $3.00",
                 "source": source} for i in range(3)]
    measurements = []
    for row in range(10):
        for column in ["# Trajectories", "Cost Web", "Cost FSM", "Cost Queries", "Cost Thinking", "Total Cost"]:
            measurements.append({"id": f"measurement:row-{row}:{column}", "row": f"Domain {row}",
                "column": column, "value": "1.00", "unit": "USD", "source": source})

    selected, coverage = bounded_synthesis_sources(packet({"evidence": evidence, "measurements": measurements}),
        "Find passages about construction costs and show linked measurements.")

    included = [value for key, value in selected.items() if key.startswith("M")]
    assert coverage["retrieved_measurements"] == 60
    assert coverage["included_measurements"] == 15
    assert coverage["omitted_measurements"] == 45
    assert coverage["by_paper"]["paper-a"] == {"retrieved": 60, "included": 15}
    assert len({value["row"] for value in included}) == 3
    assert all(value["record_ids"][0].startswith("measurement:row-") for value in included)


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


def test_large_linked_table_does_not_crowd_out_a_small_relevant_stage_table():
    from evidence_planner.revamp.synthesis import bounded_synthesis_sources

    sources = {}
    for i in range(80):
        sources[f'M{i}'] = {'text': f'Domain {i}: Cost Web = 2 USD', 'kind': 'measurement',
                            'row': f'Domain {i}', 'column': 'Cost Web',
                            'source': {'paper_id': 'paper', 'region_id': 'detail',
                                       'caption': 'Construction cost details by website.'}}
    for i, stage in enumerate(['Web', 'FSM', 'Queries', 'Thinking']):
        sources[f'STAGE{i}'] = {'text': f'{stage}: Cost = 10 USD', 'kind': 'measurement',
                                'row': stage, 'column': 'Cost',
                                'source': {'paper_id': 'paper', 'region_id': 'stages',
                                           'caption': 'Total cost for different stages.'}}
    sources['UNRELATED'] = {'text': 'Success = 90 percent', 'kind': 'measurement',
                             'row': 'Other', 'column': 'Success',
                             'source': {'paper_id': 'paper', 'region_id': 'scores', 'caption': 'Success rates.'}}
    selected, coverage = bounded_synthesis_sources(sources, 'Show construction costs and linked measurements.')
    assert all(f'STAGE{i}' in selected for i in range(4))
    assert 'UNRELATED' not in selected
    assert coverage['included_measurements'] == 24
    assert coverage['omitted_measurements'] == 61


def test_signed_change_names_operands_and_unmatched_source_keys_are_visible():
    from evidence_planner.revamp.synthesis import render_numerical

    measurements = [
        {'id': 't', 'row': 'Treatment', 'column': 'ASR', 'value': '2.4', 'unit': 'percent', 'source': {}},
        {'id': 'b', 'row': 'Baseline', 'column': 'ASR', 'value': '93.3', 'unit': 'percent', 'source': {}},
    ]
    result = {'evidence': [], 'measurements': measurements, 'analytical': {
        'operation': 'percentage_point_change', 'scope': 'Change', 'groups': [
            {'keys': [], 'value': '-90.9', 'unit': 'percentage_points', 'member_ids': ['t', 'b'],
             'contributing_count': 2, 'rounded': False}]},
        'source_list_coverage': [{'unmatched_keys': ['task-x']}]}
    answer = render_numerical(result)
    text = answer['sentences'][0]['text']
    assert '-90.9' in text
    assert 'Target: Treatment (2.4 percent)' in text
    assert 'baseline: Baseline (93.3 percent)' in text
    assert 'task-x' in answer['limitations'][0]
    assert 'No aliases were inferred' in answer['limitations'][0]
