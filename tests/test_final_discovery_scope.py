import json
from types import SimpleNamespace

import pytest

from evidence_planner.revamp.grounded_query import Scope, SourceRequest, compile_question
from evidence_planner.revamp.scope_selection import schema


def catalog_with_shortlist():
    class Index:
        regions = {"region:a": {"paper": "a"}}

        def retrieve(self, question, hinted, *, round_number, coverage_papers=(), previous_regions=()):
            return {
                "papers": {"a": {"short_name": "Agent-Oak"}},
                "source_regions": {"region:a": {"paper": "a", "caption": "Memory overview", "headers": []}},
                "source_attributes": [],
            }, {"candidate_catalog_complete": True, "round": round_number + 1}

    return SimpleNamespace(
        papers={"a": {"short_name": "Agent-Oak"}},
        scope_catalog_index=Index(),
        columns={},
    )


def scope_reply(*, discovery_scope, paper_ids=None, regions=None):
    return {
        "kind": "semantic",
        "answer_contract": "explanation",
        "discovery_scope": discovery_scope,
        "paper_ids": ["a"] if paper_ids is None else paper_ids,
        "regions": ["region:a"] if regions is None else regions,
        "labels": ["passage"],
        "purpose": "explanation",
        "needs_source_context": False,
        "context_query": "",
        "attribute_ids": [],
        "search_more": False,
        "population_scope": "selected_source",
        "multi_requests": [],
        "combine": "separate",
        "combine_direction": "higher",
    }


def compile_with_reply(question, reply, *, source_request=None):
    class Provider:
        def __init__(self, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            return {"response": {"choices": [{"message": {"content": json.dumps(reply)}}]}}

        def close(self):
            pass

    return compile_question(
        question,
        catalog_with_shortlist(),
        provider_factory=Provider,
        source_request=source_request,
    )


def test_old_scope_programs_default_to_selected_sources_and_numeric_schema_cannot_expand():
    old = Scope(kind="semantic", paper_ids=[], regions=[], labels=["passage"], purpose="explanation")
    assert old.discovery_scope == "selected_sources"

    generated = schema(Scope.model_json_schema(), {"region:a": {"paper": "a"}}, [])
    numeric, semantic = [
        branch
        for branch in generated["anyOf"]
        if branch["properties"]["multi_requests"].get("maxItems") == 0
    ]
    assert numeric["properties"]["discovery_scope"]["enum"] == ["selected_sources"]
    assert semantic["properties"]["discovery_scope"]["enum"] == ["selected_sources", "corpus"]

    with pytest.raises(ValueError, match="only available for semantic or hybrid"):
        Scope(
            kind="numerical",
            answer_contract="exact_operation",
            discovery_scope="corpus",
            paper_ids=["a"],
            regions=["region:a"],
            labels=[],
            purpose="explanation",
        )


def test_explicit_corpus_discovery_drops_shortlist_filters_but_keeps_audit():
    question = "Find research papers that describe memory for browser agents across the research corpus."
    scope, program, info = compile_with_reply(question, scope_reply(discovery_scope="corpus"))

    assert program is None
    assert scope.discovery_scope == "corpus"
    assert scope.paper_ids == []
    assert scope.regions == []
    assert info["scope"] == {
        "discovery_scope": "corpus",
        "catalog_shortlist": {"paper_ids": ["a"], "region_ids": ["region:a"]},
        "executable_scope": {"paper_ids": [], "region_ids": []},
    }
    assert info["catalog_retrieval"][0]["candidate_catalog_complete"]


def test_named_source_and_source_request_remain_source_bounded():
    question = "In Agent-Oak's paper, how does its memory design work?"
    named, _, named_info = compile_with_reply(question, scope_reply(discovery_scope="corpus"))
    assert named.discovery_scope == "selected_sources"
    assert named.paper_ids == ["a"]
    assert named.regions == ["region:a"]
    assert "catalog_shortlist" not in named_info["scope"]

    request = SourceRequest(
        paper_id="a",
        question="How does the memory design work?",
        original_excerpt=question,
        focus_excerpts=["memory design"],
        kind="semantic",
    )
    child, _, child_info = compile_with_reply(
        "How does the memory design work?", scope_reply(discovery_scope="corpus"), source_request=request
    )
    assert child.discovery_scope == "selected_sources"
    assert child.paper_ids == ["a"]
    assert child.regions == ["region:a"]
    assert "catalog_shortlist" not in child_info["scope"]
