from copy import deepcopy

import pytest

from evidence_planner.revamp.source_context import SourceContext, checked_span


def record(pid, key, text, **extra):
    return {"id": f"source_text:{pid}:{key}", "paper_id": pid,
            "data": {"raw_item": {"text": text}, "section_path": ["Methods"], **extra}}


def test_retrieves_remote_definition_with_exact_source_span_and_scope():
    records = [record("a", "caption", "Ablation performance for the experiment."),
               record("a", "definition", "Final + Planning introduces branch and prune actions to generate plans."),
               record("b", "other", "Planning uses branch and prune actions in a different study.")]
    index = SourceContext(records)
    found = index.search("Which variant introduces planning actions?", ["a"])
    assert found[0]["source_id"] == records[1]["id"]
    assert {s["paper_id"] for s in found} == {"a"}
    assert checked_span(records[1], found[0]) == records[1]["data"]["raw_item"]["text"]


def test_budget_and_source_exclusions_are_enforced():
    records = [record("a", "definition", "memory uses retrieval"),
               record("a", "excluded", "memory uses retrieval", default_retrievable=False),
               record("a", "prompt", "memory uses retrieval", section_path=["Prompts"])]
    index = SourceContext(records)
    assert len(index.search("memory retrieval", limit=1)) == 1
    assert index.search("memory retrieval", max_chars=2) == []
    assert index.search("unmatchedword") == []
    assert index.search("memory retrieval")[0]["source_id"] == records[0]["id"]


def test_long_paragraph_windows_remain_literal_and_bounded():
    item = record("a", "long", " ".join(f"term{i}" for i in range(700)))
    index = SourceContext([item])
    found = index.search("term450", limit=2, max_chars=4000)
    assert found
    for span in found:
        assert "term450" in checked_span(item, span)
    assert sum(len(s["quote"]) for s in found) <= 4000


def test_cross_paper_and_tampered_quotes_are_rejected():
    item = record("a", "definition", "A controller uses reusable policies.")
    span = SourceContext([item]).search("reusable policies")[0]
    for field, value in [("paper_id", "b"), ("quote", "fabricated"), ("char_span", [-1, 3])]:
        wrong = deepcopy(span)
        wrong[field] = value
        with pytest.raises(ValueError, match="pinned source"):
            checked_span(item, wrong)


def test_semantic_passage_fusion_preserves_literal_proof_and_ignores_headings():
    records = [record("a", "definition", "Final stage introduces branch and prune actions."),
               record("a", "heading", "Planning Actions", raw_item={"text": "Planning Actions", "label": "section_header"})]
    index = SourceContext(records)
    text = records[0]["data"]["raw_item"]["text"]
    passage = {"parent_paragraph_id": "a:definition", "char_span": [0, len(text)], "text": text}
    found = index.merge_passages(index.search("planning actions"), [passage, passage])
    assert len(found) == 1
    assert checked_span(records[0], found[0]) == text
    wrong = deepcopy(passage)
    wrong["text"] = "A fabricated capability claim."
    with pytest.raises(ValueError, match="pinned source"):
        index.merge_passages([], [wrong])


def test_code_blocks_do_not_replace_explanatory_definitions():
    code = record("a", "code", "You are a planning assistant. Use planning actions.",
                  raw_item={"text": "You are a planning assistant. Use planning actions.", "label": "code"})
    prose = record("a", "definition", "The final variant introduces planning actions.")
    index = SourceContext([code, prose])
    assert index.code_sources == {code["id"]}
    assert [s["source_id"] for s in index.search("planning actions")] == [prose["id"]]
    passage = {"parent_paragraph_id": "a:code", "text": code["data"]["raw_item"]["text"], "char_span": [0, len(code["data"]["raw_item"]["text"])]}
    assert index.merge_passages([], [passage]) == []


def test_fusion_does_not_lose_a_remote_span_in_the_same_paragraph():
    item = record("a", "long", " ".join(f"term{i}" for i in range(700)))
    index = SourceContext([item])
    text = item["data"]["raw_item"]["text"]
    end = text.index("term200")
    passage = {"parent_paragraph_id": "a:long", "char_span": [0, end], "text": text[:end]}
    lexical = index.search("term600", limit=1)
    fused = index.merge_passages(lexical, [passage], limit=2, max_chars=10000)
    assert len(fused) == 2
    assert any("term600" in checked_span(item, s) for s in fused)
    assert any("term0 " in checked_span(item, s) for s in fused)


def test_plural_question_matches_literal_singular_source_without_rewriting_it():
    item = record("a", "options", "The observation method returns input fields and page text.")
    index = SourceContext([item])
    found = index.search("Which observations are available?", ["a"])
    assert found and checked_span(item, found[0]) == item["data"]["raw_item"]["text"]
