import pytest

from evidence_planner.revamp.attributes import checked_bindings, checked_declarations


def declarations():
    text = "Final-X introduces planning actions to the controller; earlier variants are different."
    return {"s1": {"text": text}}


def test_literal_named_ownership_is_required_and_original_quote_is_retained():
    accepted, rejected = checked_declarations({"declarations": [
        {"source": "s1", "subject": "Final-X", "property": "planning actions", "relation": "introduced"},
        {"source": "s1", "subject": "Baseline-Y", "property": "planning actions", "relation": "present"},
        {"source": "absent", "subject": "Final-X", "property": "planning actions", "relation": "present"},
    ]}, declarations())
    assert len(accepted) == 1 and len(rejected) == 2
    assert accepted[0]["state"] is True
    assert accepted[0]["quote"] == declarations()["s1"]["text"]


def test_binding_does_not_allow_invented_or_duplicate_rows():
    ds, _ = checked_declarations({"declarations": [
        {"source": "s1", "subject": "Final-X", "property": "planning actions", "relation": "introduced"},
    ]}, declarations())
    did = ds[0]["id"]
    rows = {"row:x": {}, "row:baseline": {}}
    assert checked_bindings({"bindings": [{"declaration": did, "rows": []}]}, ds, rows) == {did: set()}
    for selected in [["invented"], ["row:x", "row:x"]]:
        with pytest.raises(ValueError, match="configuration binding"):
            checked_bindings({"bindings": [{"declaration": did, "rows": selected}]}, ds, rows)
    with pytest.raises(ValueError, match="explicit binding"):
        checked_bindings({"bindings": []}, ds, rows)


def test_graph_conflicts_stay_unknown_and_source_tampering_is_rejected():
    from copy import deepcopy

    from evidence_planner.revamp.attribute_graph import overlay

    base = [{"id": "source_text:s1", "kind": "source_text", "paper_id": "p", "anchor_ids": [],
             "data": {"text": "Final-X has a feature. Baseline-X lacks a feature."}},
            {"id": "row:x", "kind": "row", "paper_id": "p"}]
    quote = base[0]["data"]["text"]
    ds = [{"id": "attribute_declaration:" + str(i), "source": "source_text:s1", "char_span": [0, len(quote)],
           "quote": quote, "subject": "Final-X", "property": "feature", "state": state,
           "relation": "present" if state else "absent"} for i, state in enumerate([True, False])]
    output = {"paper_id": "p", "protocol": "test", "declarations": ds,
              "agreement": [{"declaration": d["id"], "agreed_rows": ["row:x"]} for d in ds],
              "memberships": [{"declaration_id": d["id"], "row_id": "row:x", "state": d["state"]} for d in ds]}
    added = overlay(base, [output])
    membership = next(r for r in added if r["kind"] == "attribute_membership")
    assert membership["data"]["state"] is None
    assert membership["data"]["status"] == "conflicting_source_bindings"
    wrong = deepcopy(output)
    wrong["declarations"][0]["quote"] = "Invented source."
    with pytest.raises(ValueError, match="pinned source"):
        overlay(base, [wrong])


def test_conjunctive_membership_coverage_obeys_sql_three_valued_logic():
    import sqlite3
    from types import SimpleNamespace

    from evidence_planner.revamp.attribute_access import coverage

    truth = [(True, True), (True, None), (False, None), (None, False), (None, True), (False, True)]
    rows = [f'r{i}' for i in range(len(truth))]
    catalog = SimpleNamespace(aliases={'c': 'g'}, columns={'g': {'rows': dict.fromkeys(rows)}}, row_aliases={},
        attributes={p: {'data': {'name': p}} for p in ['a','b']},
        attribute_states={p: {r: truth[i][j] for i,r in enumerate(rows)} for j,p in enumerate(['a','b'])})
    step = SimpleNamespace(attribute_filters=[SimpleNamespace(attribute_id=p, state='present') for p in ['a','b']],
                           selections=[SimpleNamespace(column='c', rows=[])])
    actual = coverage(SimpleNamespace(native=catalog), step)
    with sqlite3.connect(':memory:') as db:
        db.execute('create table truth(a integer, b integer)')
        db.executemany('insert into truth values (?,?)', truth)
        expected = db.execute('select sum((a=1 and b=1) is true), sum((a=1 and b=1) is null), sum((a=1 and b=1) is false) from truth').fetchone()
    assert (actual['supported_matching_configurations'], actual['unknown_configurations'], actual['known_nonmatching_configurations']) == expected
