from types import SimpleNamespace

from evidence_planner.revamp.grounded_query import Scope
from evidence_planner.revamp.scope_selection import bound_attributes, reporting_papers, schema

PAPERS = {"a": {"short_name": "Agent-Oak"}, "b": {"short_name": "ExampleArena"}}


def test_reporting_reference_is_distinct_from_benchmark_name():
    assert reporting_papers("What does Agent-Oak report on ExampleArena?", PAPERS) == ["a"]
    assert reporting_papers("In Agent-Oak's ablation, what changes?", PAPERS) == ["a"]
    assert reporting_papers("Which agent is best on ExampleArena?", PAPERS) == []
    assert reporting_papers("Find papers about planning.", PAPERS) == []


def test_numerical_scope_requires_a_known_nonempty_region_but_explanations_do_not():
    s = schema(Scope.model_json_schema(), {"region:x": {"paper": "a"}}, [])
    numeric, other = s["anyOf"]
    assert numeric["properties"]["regions"]["minItems"] == 1
    assert numeric["properties"]["regions"]["items"]["enum"] == ["region:x"]
    assert other["properties"]["kind"]["enum"] == ["semantic", "hybrid"]
    assert "minItems" not in other["properties"]["regions"]


def test_unbound_descriptions_cannot_be_offered_as_executable_capability_filters():
    catalog = SimpleNamespace(attributes=dict.fromkeys(["empty", "unknown", "present", "absent"], {}),
                              attribute_states={"empty": {}, "unknown": {"r": None},
                                                "present": {"r": True}, "absent": {"r": False}})
    assert set(bound_attributes(catalog)) == {"present", "absent"}
