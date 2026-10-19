from types import SimpleNamespace

import pytest

from evidence_planner.revamp.grounded_query import Scope
from evidence_planner.revamp.scope_selection import bound_attributes, reporting_papers, schema

PAPERS = {"a": {"short_name": "Agent-Oak"}, "b": {"short_name": "ExampleArena"}}


def test_reporting_reference_is_distinct_from_benchmark_name():
    assert reporting_papers("What does Agent-Oak report on ExampleArena?", PAPERS) == ["a"]
    assert reporting_papers("In Agent-Oak's ablation, what changes?", PAPERS) == ["a"]
    assert reporting_papers("Which agent is best on ExampleArena?", PAPERS) == []
    assert reporting_papers("Find papers about planning.", PAPERS) == []
    assert reporting_papers('Why does Agent-Oak require fewer tokens than ExampleArena?', PAPERS) == ['a']


def test_full_reporting_title_is_not_replaced_by_baseline_names():
    from evidence_planner.revamp.scope_selection import multi_paper_hints

    papers = PAPERS | {'c': {'short_name': 'CompositionStudy', 'title': 'Limitations of Agents on Composed Web Tasks'}}
    question = 'In Limitations of Agents on Composed Web Tasks, how do both Agent-Oak and ExampleArena perform?'
    hints = reporting_papers(question, papers)
    assert hints == ['c']
    assert multi_paper_hints(question, papers, hints) == ['c']


def test_numerical_scope_requires_a_known_nonempty_region_but_explanations_do_not():
    s = schema(Scope.model_json_schema(), {"region:x": {"paper": "a"}}, [])
    numeric, other = [b for b in s["anyOf"] if b["properties"]["multi_requests"].get("maxItems") == 0]
    assert numeric["properties"]["regions"]["minItems"] == 1
    assert numeric["properties"]["regions"]["items"]["enum"] == ["region:x"]
    assert other["properties"]["kind"]["enum"] == ["semantic", "hybrid"]
    assert "minItems" not in other["properties"]["regions"]
    assert numeric['properties']['answer_contract']['enum'] == ['exact_operation']
    assert other['properties']['answer_contract']['enum'] == ['explanation', 'qualitative_comparison']


def test_full_title_does_not_hide_a_separate_short_name_reporting_source():
    from evidence_planner.revamp.scope_selection import multi_paper_hints

    papers = PAPERS | {'c': {'short_name': 'CompositionStudy', 'title': 'Limitations of Agents on Composed Web Tasks'}}
    question = 'Compare Limitations of Agents on Composed Web Tasks and Agent-Oak.'
    assert multi_paper_hints(question, papers, reporting_papers(question, papers)) == ['c', 'a']


def test_mismatched_explicit_answer_contract_cannot_execute():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match='Answer contract'):
        Scope(kind='semantic', answer_contract='exact_operation', paper_ids=[], regions=[], labels=[], purpose='explanation')
    with pytest.raises(ValidationError, match='Answer contract'):
        Scope(kind='numerical', answer_contract='explanation', paper_ids=[], regions=[], labels=[], purpose='explanation')


def test_unbound_descriptions_cannot_be_offered_as_executable_capability_filters():
    catalog = SimpleNamespace(attributes=dict.fromkeys(["empty", "unknown", "present", "absent"], {}),
                              attribute_states={"empty": {}, "unknown": {"r": None},
                                                "present": {"r": True}, "absent": {"r": False}})
    assert set(bound_attributes(catalog)) == {"present", "absent"}


def test_benchmark_and_common_unit_words_do_not_hard_restrict_reporting_source():
    papers = {"arena": {"short_name": "ExampleArena"}, "step": {"short_name": "SteP"},
              "new": {"short_name": "NewMethod"}}
    assert reporting_papers("In the ExampleArena comparison of NewMethod variants, which wins?", papers) == []
    assert reporting_papers("What maximum number of steps (one step per action) is reported?", papers) == []
    assert reporting_papers("In ExampleArena's own paper, what is reported?", papers) == ["arena"]
    assert reporting_papers("What does SteP report?", papers) == ["step"]


def test_single_paper_schema_cannot_confuse_arithmetic_with_cross_paper_combination():
    s = schema(Scope.model_json_schema(), {"region:x": {"paper": "a"}}, [])
    single = [b for b in s["anyOf"] if b["properties"]["multi_requests"].get("maxItems") == 0]
    assert all(b["properties"]["combine"]["enum"] == ["separate"] for b in single)
    multiple = [b for b in s["anyOf"] if b not in single]
    assert all(b["properties"]["multi_requests"]["minItems"] == 2 for b in multiple)
