from types import SimpleNamespace

import pytest

from evidence_planner.revamp.grounded_runtime import EvidenceAPI, merge
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.retrieval_stages import explanation_stages, lexical_candidates
from evidence_planner.revamp.source_context import SourceContext


def query(**changes):
    return RetrievalQuery(**({"question": "How does the browser controller observe the page?",
                             "kind": "semantic", "paper_ids": ("a",),
                             "labels": ("passage", "figure"), "region_ids": ("figure:a",)}
                            | changes))


def test_figure_explanations_retrieve_remote_prose_without_cross_paper_leakage():
    original = query()
    figure, prose = explanation_stages(original, {"figure:a": "a"})
    records = [
        {"id": "figure", "paper_id": "a", "label": "figure", "record_refs": ["figure:a"]},
        {"id": "remote-prose", "paper_id": "a", "label": "passage", "record_refs": []},
        {"id": "other-paper", "paper_id": "b", "label": "passage", "record_refs": []},
        {"id": "prompt", "paper_id": "a", "label": "passage", "record_refs": []},
    ]
    api = SimpleNamespace(vectors=SimpleNamespace(records=records), template_vectors={"prompt"})
    assert EvidenceAPI.eligible_vectors(api, figure) == ["figure"]
    assert EvidenceAPI.eligible_vectors(api, prose) == ["remote-prose"]
    assert prose.limit == 6 and original.region_ids == ("figure:a",)


@pytest.mark.parametrize("changes", [
    {"retrieval_purpose": "prompt"},
    {"labels": ("figure", "chart_series")},
    {"region_ids": ()},
])
def test_other_retrieval_contracts_remain_unchanged(changes):
    original = query(**changes)
    assert explanation_stages(original, {"figure:a": "a"}) == [original]


def test_unrestricted_paper_field_is_bounded_by_nominated_sources():
    stages = explanation_stages(query(paper_ids=()), {"figure:a": "a"})
    assert stages[1].paper_ids == ("a",)
    with pytest.raises(ValueError, match="reporting-paper scope"):
        explanation_stages(query(), {"figure:a": "b"})


def test_passage_only_request_is_not_executed_twice():
    stages = explanation_stages(query(labels=("passage",)), {"figure:a": "a"})
    assert len(stages) == 1 and stages[0].region_ids == ()


def test_scoped_hybrid_retrieval_adds_bounded_passage_join_within_reporting_paper():
    original = query(kind="hybrid", labels=("passage", "figure", "table_row"))
    stages = explanation_stages(original, {"figure:a": "a"})
    assert len(stages) == 2
    assert stages[0] is original
    assert stages[1].kind == "hybrid"
    assert stages[1].labels == ("passage",)
    assert stages[1].paper_ids == ("a",)
    assert stages[1].region_ids == ()
    assert stages[1].limit == 6


def test_region_free_hybrid_corpus_query_is_not_repeated():
    original = query(kind="hybrid", paper_ids=(), region_ids=(), labels=("passage", "table_row"))
    assert explanation_stages(original, {"figure:a": "a"}) == [original]


def test_combined_retrieval_retains_cost_counters_and_deduplicates_evidence():
    result = {"work": {"entity_fetches": 3}, "vector_work": {"dot_products": 10},
              "evidence": [{"id": "shared"}], "measurements": [], "analytical": None,
              "signature": {}, "operator_ms": 1, "materialization_ms": 2, "observed_ms": 3}
    combined = merge([result, result | {"evidence": [{"id": "shared"}, {"id": "remote-prose"}]}])
    assert [e["id"] for e in combined["evidence"]] == ["shared", "remote-prose"]
    assert combined["work"]["entity_fetches"] == 6
    assert combined["vector_work"]["dot_products"] == 20
    assert combined["observed_ms"] == 6


def test_multi_part_question_keeps_evidence_for_both_clauses_in_scope():
    def paragraph(paper, key, text):
        return {"id": f"source_text:{paper}:{key}", "paper_id": paper,
                "data": {"text": text, "section_path": ["Methods"]}}
    index = SourceContext([
        paragraph("a", "options", "The observation choices are a compact view and a complete view."),
        paragraph("a", "architecture", "The controller architecture delegates tasks to a worker."),
        paragraph("b", "other", "The observation choices and controller architecture differ elsewhere."),
    ])
    found = lexical_candidates(index, "What observation choices exist, and how does the controller architecture work?", ["a"], [])
    assert {s["source_id"] for s in found} == {"source_text:a:options", "source_text:a:architecture"}
