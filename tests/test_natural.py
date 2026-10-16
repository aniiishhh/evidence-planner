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


def test_base_metric_alias_keeps_the_stored_scale_in_the_executable_query():
    from evidence_planner.natural import resolve_metric, scope_choices, scopes

    c = catalog()
    c["datasets"]["fixture"]["groups"][0].update(
        metric_id="success__source_scale_unresolved",
        base_metric="success",
        unit="source_scale_unresolved",
        metric_name="Success rate (printed scale)",
    )
    out = interpret("Show the 3 highest success rates in the WebArena paper.", c, provider_factory=no_model)
    assert out["request"]["query"]["metric_id"] == "success__source_scale_unresolved"
    available = scopes(c)
    assert any(q["id"] == "fixture:reporting:wa-main" for q in scope_choices(available, "success"))
    spec = available["fixture:reporting:wa-main"]
    with pytest.raises(ValueError, match="measurement and scale"):
        resolve_metric(spec, None)
    spec["metrics"].append({"metric_id": "success__ratio", "base_metric": "success", "unit": "ratio"})
    with pytest.raises(ValueError, match="measurement and scale"):
        resolve_metric(spec, "success")


def test_explicit_percentage_cannot_be_imposed_on_a_source_with_unknown_scale():
    c = catalog()
    c["datasets"]["fixture"]["groups"][0].update(
        metric_id="success__source_scale_unresolved", base_metric="success", unit="source_scale_unresolved"
    )

    with pytest.raises(ValueError, match="scale is unresolved"):
        interpret(
            "Show the 3 highest success percentages in the WebArena paper.", c, provider_factory=no_model
        )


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


def test_minimum_and_maximum_language_preserves_aggregate_semantics():
    for word, function, direction in (("minimum", "min", "lower"), ("maximum", "max", "higher")):
        result = interpret(
            f"What is the {word} success rate in the WebArena paper?",
            catalog(),
            provider_factory=no_model,
        )
        q = result["request"]["query"]
        assert q["operation"] == "aggregate" and q["aggregate"] == function
        assert q["direction"] == direction and q["reporting_group"] == "wa-main"


def corpus_catalog():
    c = catalog()
    c["datasets"]["automatic"] = {
        "groups": [
            {
                "scope_type": "reporting",
                "scope_id": f"group-{i}",
                "paper_id": f"paper-{i // 2}",
                "title": f"Study{i // 2}: Research results",
                "scope_label": f"Study{i // 2} · {'Test' if i % 2 else 'Dev'} (%)",
                "header": "Test (%)" if i % 2 else "Dev (%)",
                "context_axes": [],
                "metric_id": "success",
                "unit": "percent",
                "direction": "higher",
            }
            for i in range(100)
        ]
    }
    c["papers"] += [{"paper_id": f"paper-{i}", "title": f"Study{i}: Research results"} for i in range(50)]
    return c


def test_named_paper_clarification_only_offers_its_groups_and_keeps_source_labels():
    c = corpus_catalog()
    result = interpret("Show the 3 highest success rates in paper-6.", c, provider_factory=no_model)
    assert result["kind"] == "clarify"
    assert {x["id"] for x in result["choices"]} == {
        "automatic:reporting:group-12",
        "automatic:reporting:group-13",
    }
    assert all("Study6" in x["label"] for x in result["choices"])
    selected = interpret(
        "Show the 3 highest success rates in paper-6.",
        c,
        provider_factory=no_model,
        scope_choice="automatic:reporting:group-12",
    )
    assert selected["request"]["query"]["reporting_group"] == "group-12"
    with pytest.raises(ValueError, match="conflicts"):
        interpret(
            "Show the 3 highest success rates in paper-6.",
            c,
            provider_factory=no_model,
            scope_choice="automatic:reporting:group-14",
        )


def test_model_scope_context_is_bounded_to_named_paper_or_explicit_choice():
    import json

    calls = []

    class Fake:
        def __init__(self, **kwargs):
            pass

        def chat(self, messages, **kwargs):
            payload = json.loads(messages[-1]["content"])
            calls.append(payload)
            proposal = {
                "kind": "clarify",
                "dataset": None,
                "scope_type": None,
                "scope_id": None,
                "metric_id": "success",
                "operation": "topk",
                "direction": "higher",
                "k": 3,
                "filters": {},
                "paper_id": None,
                "mode": "exact",
                "predicate_id": None,
                "clarification": "Which study should provide these values?",
            }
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

    question = "Please provide an ordered list of the 3 highest success values in Study6."
    result = interpret(question, corpus_catalog(), provider_factory=Fake)
    assert len(calls[-1]["scopes"]) == 2
    assert all(s["paper_id"] == "paper-6" for s in calls[-1]["scopes"].values())
    assert len(result["choices"]) == 2
    interpret(question, corpus_catalog(), provider_factory=Fake, scope_choice="automatic:reporting:group-12")
    assert list(calls[-1]["scopes"]) == ["automatic:reporting:group-12"]
    interpret(
        "Please provide an ordered list of the 3 highest success values.",
        corpus_catalog(),
        provider_factory=Fake,
    )
    assert calls[-1]["scopes"] == {} and calls[-1]["scope_selection_required"]


def test_explicit_automatic_data_uses_source_choices_without_exposing_ids_in_question():
    c = catalog()
    c["datasets"]["automatic"] = {
        "groups": [
            {
                "scope_id": "automatic-region",
                "scope_type": "reporting",
                "metric_id": "success",
                "title": "WebArena source table",
                "unit": "percent",
                "direction": "higher",
                "paper_id": "2307.13854v4",
            }
        ]
    }
    question = "Show the 3 highest success rates from the automatic extraction of the WebArena paper."
    first = interpret(question, c, provider_factory=no_model)
    assert first["kind"] == "numerical"
    assert first["request"]["dataset"] == "automatic"
    c["datasets"]["automatic"]["groups"].append(
        dict(c["datasets"]["automatic"]["groups"][0], scope_id="second-region")
    )
    ambiguous = interpret(question, c, provider_factory=no_model)
    assert ambiguous["kind"] == "clarify"
    assert {choice["id"] for choice in ambiguous["choices"]} == {
        "automatic:reporting:automatic-region",
        "automatic:reporting:second-region",
    }
    chosen = interpret(
        question, c, provider_factory=no_model, scope_choice="automatic:reporting:automatic-region"
    )
    assert chosen["request"]["dataset"] == "automatic"
    assert chosen["request"]["query"]["reporting_group"] == "automatic-region"
    with pytest.raises(ValueError, match="data generation"):
        interpret(question, c, provider_factory=no_model, scope_choice="fixture:reporting:wa-main")
