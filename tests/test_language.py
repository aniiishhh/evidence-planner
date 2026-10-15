import pytest

from evidence_planner.language import explicit_request, intent_schema
from evidence_planner.models import Query


def test_literal_request_and_no_discarded_conditions():
    groups = [
        {"scope_field": "reporting_group", "scope_id": "wa-main", "metric_id": "success"},
        {"scope_field": "reporting_group", "scope_id": "wa-main", "metric_id": "latency"},
    ]
    anchors, query = explicit_request(
        "Show the three highest machine success-rate claims in the reporting group wa-main.", groups
    )
    assert query.k == 3
    assert query.reporting_group == "wa-main"
    assert query.filters == {"agent_kind": "machine"}
    assert anchors["direction"] == "higher"
    _, incomplete = explicit_request(
        "Show the three highest success claims in wa-main using a hierarchical agent.", groups
    )
    assert incomplete is None  # Must not quietly drop the semantic condition.
    _, no_scope = explicit_request("Show the three highest success claims", groups)
    assert no_scope is None
    _, ambiguous = explicit_request("Show the three highest success and latency claims in wa-main", groups)
    assert ambiguous is None
    with pytest.raises(ValueError):
        explicit_request("Show top 0 highest success in wa-main", groups)


def test_model_schema_cannot_silently_fill_query_defaults():
    schema = intent_schema(Query.model_json_schema())
    assert set(schema["properties"]) == set(schema["required"])
    assert "default" not in schema["properties"]["k"]
