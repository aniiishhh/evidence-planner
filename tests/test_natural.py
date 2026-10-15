import pytest

from evidence_planner.natural import interpret


def catalog():
    def g(sid, kind="reporting"):
        return {
            "scope_id": sid,
            "scope_type": kind,
            "metric_id": "success",
            "title": sid,
            "unit": "percent",
            "direction": "higher",
        }

    return {
        "datasets": {
            "fixture": {"groups": [g("wa-main")]},
            "mock": {"groups": [g("mock-0", "comparison"), g("mock-1", "comparison")]},
        },
        "papers": [{"paper_id": "2307.13854v4", "title": "WebArena"}],
        "predicate_policies": {"mock": {"predicate_id": "hierarchical", "generation": "v1"}},
    }


def no_model(**kwargs):
    raise AssertionError("Simple supported language should not need inference")


def test_natural_examples_compile_without_canned_query_lookup():
    c = catalog()
    numeric = interpret(
        "Show the 5 highest success rates in the WebArena paper.", c, provider_factory=no_model
    )
    assert numeric["request"]["query"]["reporting_group"] == "wa-main"
    assert numeric["request"]["query"]["k"] == 5
    semantic = interpret("Find three papers about browser agent memory.", c, provider_factory=no_model)
    assert semantic["kind"] == "semantic" and semantic["request"]["query"]["k"] == 3
    hybrid = interpret(
        "In the rare-bottom mock study, which 5 vision agents using hierarchical planning have the highest success rate?",
        c,
        provider_factory=no_model,
    )
    q = hybrid["request"]["query"]
    assert hybrid["kind"] == "hybrid" and q["numerical"]["comparison_scope"] == "mock-1"
    assert q["numerical"]["filters"] == {"modality": "vision", "agent_kind": "machine"}
    assert q["policy_generation"] == "v1"
    average = interpret(
        "What is the average success rate in the frequent-top mock study?", c, provider_factory=no_model
    )
    assert average["request"]["query"]["operation"] == "aggregate"
    assert average["request"]["query"]["aggregate"] == "mean"


def test_missing_scope_is_a_choice_and_cannot_be_overridden_inconsistently():
    question = "Show the 3 highest success rates."
    result = interpret(question, catalog(), provider_factory=no_model)
    assert result["kind"] == "clarify" and len(result["choices"]) == 3
    chosen = interpret(
        question, catalog(), provider_factory=no_model, scope_choice="fixture:reporting:wa-main"
    )
    assert chosen["request"]["query"]["reporting_group"] == "wa-main"
    with pytest.raises(ValueError, match="conflicts"):
        interpret(
            "Show the 3 highest success rates in the WebArena paper.",
            catalog(),
            provider_factory=no_model,
            scope_choice="mock:comparison:mock-1",
        )
    with pytest.raises(ValueError, match="between 1 and 50"):
        interpret("Show the 0 highest success rates.", catalog(), provider_factory=no_model)


def test_model_proposals_are_validated_and_do_not_replace_numerical_queries_with_search():
    proposal = {
        "kind": "semantic",
        "dataset": None,
        "scope_type": None,
        "scope_id": None,
        "metric_id": None,
        "operation": "topk",
        "direction": "higher",
        "k": 3,
        "filters": {},
        "paper_id": None,
        "mode": "exact",
        "predicate_id": None,
        "clarification": None,
    }

    class Fake:
        def __init__(self, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            import json

            return {
                "response": {
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(proposal)}}]
                },
                "request": {"model": "test-model"},
                "elapsed_ms": 1,
                "replayed": True,
            }

        def close(self):
            pass

    with pytest.raises(ValueError, match="numerical request"):
        interpret(
            "Which 3 agents have the highest success with an unusual condition?",
            catalog(),
            provider_factory=Fake,
        )
    proposal.update(
        kind="numerical",
        dataset="fixture",
        scope_type="reporting",
        scope_id="wa-main",
        metric_id="success",
        filters={"agent_kind": "machine"},
    )
    out = interpret(
        "Please provide an ordered list of the three highest success values from the WebArena paper.",
        catalog(),
        provider_factory=Fake,
    )
    assert out["parser"] == "validated_model" and out["request"]["query"]["k"] == 3
    proposal["k"] = 4
    with pytest.raises(ValueError, match="changed an explicit limit"):
        interpret(
            "Please provide an ordered list of the three highest success values from the WebArena paper.",
            catalog(),
            provider_factory=Fake,
        )


def test_flexible_numerical_wording_does_not_add_semantic_conditions():
    result = interpret(
        "Please compare the best four vision-based configurations from the rare-bottom mock study by success rate.",
        catalog(),
        provider_factory=no_model,
    )
    assert result["kind"] == "numerical"
    assert result["request"]["query"]["k"] == 4
    assert result["request"]["query"]["filters"] == {"agent_kind": "machine", "modality": "vision"}


def test_multiple_measurements_and_populations_do_not_silently_collapse():
    for question in (
        "Show the 3 highest success and cost values in the rare-bottom mock study.",
        "Show the 3 highest success rates in the rare-bottom and frequent-top mock study.",
    ):
        result = interpret(question, catalog(), provider_factory=no_model)
        assert result["kind"] == "clarify" and "request" not in result


def test_model_cannot_add_an_unrequested_hybrid_predicate():
    import json

    proposal = {
        "kind": "hybrid",
        "dataset": "mock",
        "scope_type": "comparison",
        "scope_id": "mock-1",
        "metric_id": "success",
        "operation": "topk",
        "direction": "higher",
        "k": 3,
        "filters": {"agent_kind": "machine"},
        "paper_id": None,
        "mode": "exact",
        "predicate_id": "hierarchical",
        "clarification": None,
    }

    class Fake:
        def __init__(self, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            return {
                "response": {
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(proposal)}}]
                },
                "request": {"model": "fake"},
                "elapsed_ms": 1,
                "replayed": True,
            }

        def close(self):
            pass

    with pytest.raises(ValueError, match="added a capability condition"):
        interpret(
            "Provide an ordered list of the 3 highest success rates in the rare-bottom mock study.",
            catalog(),
            provider_factory=Fake,
        )
