"""Independent SQLite/Decimal/Fraction references for source-column operations."""

import sqlite3
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from evidence_planner.revamp.analytical import execute, quantity
from evidence_planner.revamp.query import Query
from evidence_planner.revamp.runtime import PilotAPI


@pytest.fixture(scope="module")
def api():
    if not Path("data/revamp/searchable-pilot-v1/manifest.json").exists():
        pytest.skip("Local published pilot required")
    a = PilotAPI(".", verify=False)
    yield a
    a.close()


def query(api, **kwargs):
    g = next(
        g
        for g in api.groups.values()
        if g["paper_id"] == "2602.14296v1" and g["header"] == "Cost Per Trajectory"
    )
    return Query(
        **(
            dict(
                question="operator verification",
                kind="numerical",
                paper_ids=(g["paper_id"],),
                group_id=g["id"],
                operation="sum",
            )
            | kwargs
        )
    )


@pytest.mark.parametrize("op", ["sum", "mean", "count", "distinct", "count_distinct"])
def test_aggregate_matches_independent_sql_and_fraction(api, op):
    q = query(api, operation=op)
    records = [
        r
        for r in api.store.records("measurement")
        if r["data"].get("group_id") == q.group_id and r["data"]["source_numeric_eligible"]
    ]
    values = [r["data"]["value"]["raw_decimal"] for r in records]
    db = sqlite3.connect(":memory:")
    db.execute("create table samples(v text)")
    db.executemany("insert into samples values (?)", [(v,) for v in values])
    sql_count = db.execute("select count(*) from samples").fetchone()[0]
    sql_distinct = db.execute("select count(distinct cast(v as real)) from samples").fetchone()[0]
    db.close()
    actuals = [api.execute(q, p["id"]) for p in api.plans(q) if p["eligible"]]
    assert all(a["signature"] == actuals[0]["signature"] for a in actuals)
    item = actuals[0]["analytical"]["groups"][0]
    expected = (
        Fraction(sql_count if op == "count" else sql_distinct)
        if op in {"count", "distinct", "count_distinct"}
        else sum((Fraction(Decimal(v)) for v in values), Fraction()) / (sql_count if op == "mean" else 1)
    )
    assert Fraction(int(item["numerator"]), int(item["denominator"])) == expected


def test_missing_count_is_not_numeric_count(api):
    g = next(g for g in api.groups.values() if g["excluded_counts"]["missing"])
    q = query(api, group_id=g["id"], operation="count", count_mode="missing")
    plans = api.plans(q)
    assert not next(p for p in plans if p["id"] == "N_ORDER")["eligible"]
    results = [api.execute(q, p["id"]) for p in plans if p["eligible"]]
    assert results[0]["signature"] == results[1]["signature"]
    assert int(results[0]["analytical"]["groups"][0]["value"]) == g["excluded_counts"]["missing"]


def test_grouping_uses_literal_configuration_join(api):
    g = next(
        g
        for g in api.groups.values()
        if g["region_id"] == "region:2510.01524v1-table-2" and g["unit"] == "percent"
    )
    q = query(api, group_id=g["id"], operation="mean", group_by=("backbone",))
    results = [api.execute(q, p["id"]) for p in api.plans(q) if p["eligible"]]
    assert all(r["signature"] == results[0]["signature"] for r in results)
    rows = results[0]["analytical"]["groups"]
    assert {r["keys"][0] for r in rows} == {"gpt-4.1", "gemini-2.5-flash", "gpt-5-mini"}
    assert sum(r["contributing_count"] for r in rows) == g["count"]


def test_exact_rational_nonterminating_large_values_and_empty_mean(api):
    assert quantity(Fraction(1, 3))["denominator"] == "3"
    assert quantity(Fraction(1, 3))["value"] == "0.333333333333"
    assert (
        quantity(Fraction(Decimal("123456789012345678901234567890.01")))["value"]
        == "123456789012345678901234567890.01"
    )
    q = query(api, operation="mean", lower="1000000")
    assert api.execute(q, "N_POST")["analytical"]["groups"][0]["value"] is None


def test_paired_arithmetic_checks_context_and_zero():
    class Request:
        operation = "relative_change"
        operand_rows = ("new", "old")
        group_by = ()
        group_id = "g"
        row_contains = ""
        row_filters = ()
        exclude_rows = ()
        count_mode = "numeric"

    def record(name, value, context="same"):
        return {
            "id": name,
            "kind": "measurement",
            "data": {
                "group_id": "g",
                "source_numeric_eligible": True,
                "context_id": context,
                "value": {"kind": "printed", "raw_decimal": value},
                "source_fact": {"row_label": {"text": name}},
            },
        }

    class Reader:
        def __init__(self, rows):
            self.rows = rows

        def posting(self, *args):
            return list(self.rows)

        def get(self, oid):
            return self.rows[oid]

    group = {"region_id": "r", "unit": "percent"}
    rows = {"new": record("new", "30"), "old": record("old", "20")}
    answer, _ = execute(Request(), "N_POST", Reader(rows), group, lambda *args: True)
    assert answer["groups"][0]["value"] == "50"
    rows["old"] = record("old", "0")
    with pytest.raises(ValueError, match="zero"):
        execute(Request(), "N_POST", Reader(rows), group, lambda *args: True)
    rows["old"] = record("old", "20", "other")
    with pytest.raises(ValueError, match="context"):
        execute(Request(), "N_POST", Reader(rows), group, lambda *args: True)


def test_configuration_identity_uses_condition_cells():
    from evidence_planner.revamp.analytical import configurations

    records = {}
    # A metric-block duplicate shares physical words; a different condition shares only the label.
    for suffix, condition_word in (("a", "w2"), ("b", "w2"), ("c", "w3")):
        records[f"configuration:{suffix}"] = dict(
            id=f"configuration:{suffix}",
            kind="configuration",
            parent_ids=["region:x"],
            data={"label": "same model", "fields": []},
        )
        records[f"row:{suffix}"] = {"data": {"cell_ids": [f"cell:{suffix}"]}}
        records[f"cell:{suffix}"] = {
            "data": {
                "row_label": {"word_ids": ["w1"]},
                "role": "configuration",
                "source": {"word_ids": [condition_word]},
            }
        }

    class Reader:
        def get(self, oid):
            return records[oid]

        def posting(self, *args):
            return [f"configuration:{s}" for s in "abc"]

    q = Query(question="count configurations", kind="numerical", operation="count", paper_ids=(), group_id="rows:x")
    result, _ = configurations(q, "N_POST", Reader(), {"region_id": "region:x"})
    assert result["groups"][0]["value"] == "2"
    assert result["groups"][0]["member_ids"] == ["configuration:a", "configuration:c"]
