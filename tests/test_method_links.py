import pytest

from evidence_planner.method_links import candidate_records, identity, validate_decision


def fixtures():
    cfg = {"id": "configuration-b", "source_axes": [{"header": "Method", "text": "Agent-B"}]}
    papers = [
        {"paper_id": "reporter", "title": "Agent-A: A method"},
        {"paper_id": "origin", "title": "Agent-B: Another method"},
    ]
    subject = identity(cfg, {"name": "Agent-B"}, {"reporter"}, papers)
    records = [
        {
            "id": "a",
            "paper_id": "reporter",
            "content": "We introduce Agent-A, whose planner delegates subtasks to its executor.",
            "source_sha256": "sha-a",
        },
        {
            "id": "b",
            "paper_id": "origin",
            "content": "We introduce Agent-B, our new web agent.",
            "source_sha256": "sha-b",
        },
        {
            "id": "c",
            "paper_id": "origin",
            "content": "Our planner delegates each subtask to a separate browser executor.",
            "source_sha256": "sha-b",
        },
        {
            "id": "d",
            "paper_id": "origin",
            "content": "Agent-B delegates subtasks from a planner to its executor.",
            "source_sha256": "sha-b",
        },
    ]
    return subject, records, cfg, papers


def test_named_origin_excludes_reporting_paper_and_respects_development_scope():
    subject, records, cfg, papers = fixtures()
    assert subject["own_title_paper_id"] == "origin"
    assert [r["id"] for r in candidate_records(subject, records)] == ["b", "c", "d"]
    assert candidate_records(subject, records, allowed_papers={"reporter"}) == []
    generic = identity(cfg, {"name": "GPT-4"}, {"reporter"}, papers)
    assert generic["generic_identity"]
    assert candidate_records(generic, records) == []


def test_property_and_attribution_need_checked_quotes_for_correct_subject():
    subject, records, _, _ = fixtures()
    proposal = {
        "decision": "true",
        "attribution": "own_method_definition",
        "source_id": "c",
        "quote": records[2]["content"],
        "attribution_source_id": "b",
        "attribution_quote": records[1]["content"],
        "variant_supported": True,
        "reason": "Two controllers.",
    }
    valid = validate_decision(subject, records, proposal)
    assert valid["decision"] == "true"
    assert valid["quote_matches_source"]
    for change in (
        {"source_id": "a", "quote": records[0]["content"]},
        {"attribution_source_id": "a", "attribution_quote": records[0]["content"]},
        {"quote": "Invented supporting quote."},
        {"variant_supported": False},
        {"attribution": "named_subject"},
    ):
        result = validate_decision(subject, records, dict(proposal, **change))
        assert result["decision"] == "unknown"
        assert result["raw_decision"] == "true" and result["validation_warnings"]
    named = dict(proposal, attribution="named_subject", source_id="d", quote=records[3]["content"])
    assert validate_decision(subject, records, named)["decision"] == "true"
    negative = dict(named, decision="false")
    assert validate_decision(subject, records, negative)["decision"] == "unknown"


def test_modified_baseline_never_inherits_unmodified_family_property():
    _, records, cfg, papers = fixtures()
    subject = identity(cfg, {"name": "Agent-B + Judge"}, {"reporter"}, papers)
    assert subject["requires_variant_quote"]
    answer = {
        "decision": "true",
        "attribution": "named_subject",
        "source_id": "d",
        "quote": records[3]["content"],
        "variant_supported": True,
        "reason": "A planner.",
    }
    assert validate_decision(subject, records, answer)["decision"] == "unknown"
    with pytest.raises(ValueError):
        validate_decision(subject, records, dict(answer, decision="yes"))


def test_sentence_ids_resolve_only_consecutive_literal_source_words():
    from evidence_planner.method_links import resolve_sentences, sentence_input

    _, records, _, _ = fixtures()
    records = [
        dict(
            records[1],
            content="We introduce Agent-B. Our planner delegates tasks. It uses a browser executor.",
        ),
        records[0],
    ]
    model_input, spans = sentence_input(records)
    assert len(model_input[0]["sentences"]) == 3
    source_id, quote = resolve_sentences(["r0.s0", "r0.s1"], spans)
    assert source_id == "b" and quote == "We introduce Agent-B. Our planner delegates tasks."
    assert quote in records[0]["content"]
    for invalid in (
        ["r99.s0"],
        ["r0.s1", "r0.s0"],
        ["r0.s0", "r0.s2"],
        ["r0.s0", "r1.s0"],
        ["r0.s0", "r0.s0"],
    ):
        with pytest.raises(ValueError):
            resolve_sentences(invalid, spans)
    assert resolve_sentences([], spans) == (None, None)


def test_parenthetical_architecture_variant_is_not_erased_as_a_citation():
    _, records, cfg, papers = fixtures()
    subject = identity(cfg, {"name": "Agent-B (text-only)"}, {"reporter"}, papers)
    assert subject["literal_name"] == "Agent-B"
    assert subject["variant_name"] == "Agent-B (text-only)"
    assert subject["requires_variant_quote"]
    answer = {
        "decision": "true",
        "attribution": "named_subject",
        "source_id": "d",
        "quote": records[3]["content"],
        "variant_supported": True,
        "reason": "A planner.",
    }
    assert validate_decision(subject, records, answer)["decision"] == "unknown"
