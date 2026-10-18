import sqlite3
from decimal import Decimal

from evidence_planner.revamp.mock_evidence import generate
from evidence_planner.revamp.representations import validate_records


def test_aligned_mock_graph_nested_and_truth_independent():
    small, reps, truth = generate(1000, 5101)
    larger, _, _ = generate(2000, 5101)
    large = {r["id"]: r for r in larger}
    assert all(large[r["id"]] == r for r in small)
    validate_records(small, reps)
    assert sum(r["kind"] == "measurement" for r in small) == 1000
    assert len(truth) == 995
    assert {r["label"] for r in reps} == {"table_row", "figure", "chart_series", "passage"}
    assert all(r["data"]["synthetic"] for r in small)
    facts = {r["id"]: r for r in small if r["kind"] == "measurement"}
    db = sqlite3.connect(":memory:")
    db.execute("create table truth (id text, metric text, value text, backbone text)")
    db.executemany("insert into truth values (?,?,?,?)", [(t["measurement_id"], t["metric"], t["value"], t["backbone"]) for t in truth])
    ids = db.execute("select id, value from truth where metric=? and value is not null", ("Success (%)",)).fetchall()
    assert ids
    assert max(Decimal(value) for _, value in ids) == max(
        Decimal(r["data"]["value"]["raw_decimal"]) for r in facts.values()
        if r["data"].get("source_fact", {}).get("metric") == "Success (%)"
        and r["data"]["value"]["kind"] == "printed")
    assert any(t["value"] is None for t in truth)
    assert any(t["conflict"] for t in truth)
    assert all(not r["data"]["source_numeric_eligible"] for r in facts.values() if r["data"]["source_kind"] == "chart_point")
    db.close()
