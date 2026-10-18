from evidence_planner.revamp.mock_attributes import build
from evidence_planner.revamp.mock_evidence import generate
from evidence_planner.revamp.representations import validate_records
from evidence_planner.revamp.source_adapter import digest
from evidence_planner.revamp.source_context import checked_span


def test_generated_field_truth_has_explicit_negatives_and_retains_unknowns():
    records, reps, _ = generate(1000, 819)
    before = digest(records)
    additions = build(records)
    validate_records([*records, *additions], reps)
    assert digest(records) == before
    attributes = {r["id"]: r for r in additions if r["kind"] == "attribute"}
    aid = next(a for a, r in attributes.items() if r["data"]["name"] == "Planning = hierarchical")
    members = [
        r for r in additions if r["kind"] == "attribute_membership" and r["data"]["attribute_id"] == aid
    ]
    assert sum(r["data"]["state"] is True for r in members) == 50
    assert sum(r["data"]["state"] is False for r in members) == 100
    assert len(members) == 150  # 49 rows explicitly say unknown, not false.
    registry = {r["id"]: r for r in records}
    declaration = next(r for r in additions if r["kind"] == "attribute_declaration")
    d = declaration["data"]
    source = registry[d["source"]]
    span = {
        "id": f"{source['id']}@0:{len(d['quote'])}",
        "source_id": source["id"],
        "paper_id": source["paper_id"],
        "char_span": d["char_span"],
        "quote": d["quote"],
    }
    assert checked_span(source, span) == source["data"]["source"]["text"]
    assert all(r["data"]["synthetic"] for r in additions)
