"""Source-table composition: SQL membership/order and independent decimal checks."""

import copy
import json
import sqlite3
from decimal import Decimal

import pytest

from evidence_planner.models import Observation
from evidence_planner.planner import CostModel
from evidence_planner.source_table_catalog import SourceTableCatalog
from evidence_planner.source_table_contracts import SourceCell, SourceTableQuery
from evidence_planner.source_table_planner import OUTER_FEATURES, CompositionCosts, SourceTablePlanner
from evidence_planner.storage import Store


def fixture_data(duplicate=False):
    cfgs = {
        "a": ("p", "Agent A", "M1"),
        "b": ("p", "Agent B", "M1"),
        "astar": ("p", "Agent A*", "M1"),
        "h": ("p", "Human", "human"),
        "a2": ("p", "  AGENT  A ", "m1"),
        "b2": ("p", "Agent B", "M1"),
        "c": ("p", "Agent C", "M1"),
        "other": ("other-paper", "Agent A", "M1"),
    }
    columns = {
        "a": ("p", 0, "A", "success", "percent"),
        "price": ("p", 0, "Price", "cost", "usd"),
        "b": ("p", 1, "B", "success", "percent"),
        "other": ("other-paper", 0, "A", "success", "percent"),
    }
    entities = dict(
        paper=[{"id": p} for p in ("p", "other-paper")],
        benchmark=[{"id": "benchmark"}],
        metric=[{"id": "success", "unit": "percent"}, {"id": "cost", "unit": "usd"}],
        method=[{"id": cfg} for cfg in cfgs],
        method_configuration=[
            dict(
                id=cfg,
                method_id=cfg,
                name=method,
                source_axes=[
                    dict(role="method", header="Method", text=method),
                    dict(role="configuration", header="Model", text=model),
                ],
            )
            for cfg, (paper, method, model) in cfgs.items()
        ],
        reporting_group=[
            dict(id="group-" + col, paper_id=p, table_index=t, header=h)
            for col, (p, t, h, metric, unit) in columns.items()
        ],
        evidence=[],
    )
    values = [
        ("z-a", "a", "a", "20.3"),
        ("a-b", "a", "b", "20.3"),
        ("star", "a", "astar", "21.1"),
        ("human", "a", "h", "99.9"),
        ("pa", "price", "a", "1.20"),
        ("pb", "price", "b", "2.00"),
        ("a2", "b", "a2", "18.1"),
        ("b2", "b", "b2", "10.1"),
        ("c", "b", "c", "0.0"),
        ("other", "other", "other", "999.0"),
    ]
    if duplicate:
        values.append(("duplicate", "a", "a", "20.4"))
    observations = []
    for oid, col, cfg, raw in values:
        paper, table, header, metric, unit = columns[col]
        entities["evidence"].append(dict(id="e-" + oid, paper_id=paper, table_index=table))
        observations.append(
            Observation(
                id=oid,
                paper_id=paper,
                configuration_id=cfg,
                reporting_group="group-" + col,
                benchmark_id="benchmark",
                metric_id=metric,
                value=float(raw),
                raw_value=raw,
                raw_unit=unit,
                unit=unit,
                printed_decimal_places=len(raw.partition(".")[2]),
                evidence_id="e-" + oid,
                agent_kind="human" if cfg == "h" else "machine",
                origin="fixture",
                annotation_status="test_fixture",
            )
        )
    return dict(schema="engine-v2", observations=[o.model_dump() for o in observations], entities=entities)


@pytest.fixture
def relation(tmp_path):
    data = fixture_data()
    Store.build(
        tmp_path / "db", [Observation.model_validate(o) for o in data["observations"]], data["entities"]
    )
    catalog = SourceTableCatalog(data)
    planner = SourceTablePlanner(catalog, CostModel([0.01, 0.001, 0.002, 0.001, 0.0001, 0.0001, 0.001]))
    columns = {c["header"]: c["id"] for c in catalog.columns.values() if c["paper_id"] == "p"}
    rows = {oid: catalog.observations[oid]["row_id"] for oid in ("z-a", "a-b", "star", "c", "human")}
    sql = sqlite3.connect(":memory:")
    sql.execute("create table claims(id text, col text, logical_row text, value real, kind text)")
    # Explicit fixture logical identities, independent of catalog hash generation.
    logical = {
        "a": "A",
        "a2": "A",
        "b": "B",
        "b2": "B",
        "astar": "A*",
        "c": "C",
        "h": "Human",
        "other": "Other",
    }
    sql.executemany(
        "insert into claims values(?,?,?,?,?)",
        [
            (o["id"], o["reporting_group"], logical[o["configuration_id"]], o["value"], o["agent_kind"])
            for o in data["observations"]
        ],
    )
    with Store(tmp_path / "db") as store:
        yield store, catalog, planner, columns, rows, sql, data
    sql.close()


def test_scan_probe_and_late_projection_agree_with_sql_at_tie_boundary(relation):
    store, catalog, planner, cols, rows, sql, _ = relation
    assert rows["z-a"] == catalog.observations["a2"]["row_id"]
    for direction in ("higher", "lower"):
        for k in (1, 2, 3, 20):
            q = SourceTableQuery(
                paper_id="p",
                table_indices=[0, 1],
                columns=[cols["A"], cols["B"], cols["Price"]],
                operation="rank",
                rank_column=cols["A"],
                direction=direction,
                k=k,
            )
            run = planner.run(store, q, compare=True)
            assert set(run["alternatives"]) == {"column_scans", "row_probes", "rank_then_project"}
            expected = sql.execute(
                "select id,logical_row from claims where col='group-a' and kind='machine' order by value "
                + ("desc" if direction == "higher" else "asc")
                + ",id asc limit ?",
                (k,),
            ).fetchall()
            for result in run["alternatives"].values():
                assert [r["cells"][cols["A"]]["claims"][0]["id"] for r in result["rows"]] == [
                    oid for oid, name in expected
                ]
                assert result["missing_rank_rows"] == [rows["c"]]
                assert result["source_complete"] is None
                for row, (_, logical_row) in zip(result["rows"], expected, strict=True):
                    for header, group in [("B", "group-b"), ("Price", "group-price")]:
                        ids = [o["id"] for o in row["cells"][cols[header]]["claims"]]
                        assert ids == [
                            o[0]
                            for o in sql.execute(
                                "select id from claims where col=? and logical_row=? order by id",
                                (group, logical_row),
                            )
                        ]
            # Force each unchanged numerical operator below the composition.
            for native_plan in ("P01", "P02", "P03", "P04"):
                candidate = copy.deepcopy(run["explain"]["candidates"][0])
                for child in candidate["children"]:
                    child["plan"] = native_plan
                result = planner.execute(store, q, candidate)
                assert [r["cells"][cols["A"]]["claims"][0]["id"] for r in result["rows"]] == [
                    oid for oid, name in expected
                ]


def test_mixed_units_project_separately_and_missing_is_not_zero(relation):
    store, _, planner, cols, rows, _, _ = relation
    q = SourceTableQuery(
        paper_id="p",
        table_indices=[0, 1],
        columns=[cols["A"], cols["B"], cols["Price"]],
        rows=[rows["star"], rows["c"]],
    )
    result = planner.run(store, q, compare=True)["execution"]
    cells = {r["row"]["id"]: r["cells"] for r in result["rows"]}
    assert cells[rows["c"]][cols["A"]] == dict(status="missing_stored_claim", claims=[])
    assert cells[rows["c"]][cols["B"]]["claims"][0]["raw_value"] == "0.0"
    assert cells[rows["star"]][cols["Price"]]["status"] == "missing_stored_claim"
    with pytest.raises(ValueError, match="same metric and unit"):
        planner.choose(
            store, q.model_copy(update=dict(operation="rank", rank_axis="columns", rows=[rows["z-a"]]))
        )


def test_column_ranking_and_cross_column_rational_arithmetic(relation):
    store, _, planner, cols, rows, _, _ = relation
    q = SourceTableQuery(
        paper_id="p",
        table_indices=[0, 1],
        columns=[cols["A"], cols["B"]],
        rows=[rows["z-a"]],
        operation="rank",
        rank_axis="columns",
        direction="lower",
        k=1,
    )
    result = planner.run(store, q, compare=True)["execution"]
    assert [c["id"] for c in result["columns"]] == [cols["B"]]
    q = SourceTableQuery(
        paper_id="p",
        table_indices=[0, 1],
        columns=[cols["A"], cols["B"]],
        operation="difference",
        left=SourceCell(row_id=rows["z-a"], column_id=cols["A"]),
        right=SourceCell(row_id=rows["z-a"], column_id=cols["B"]),
    )
    answer = planner.run(store, q, compare=True)["execution"]["answer"]
    assert Decimal(answer["decimal_value"]) == Decimal("20.3") - Decimal("18.1")
    assert answer["exact_rational"] == dict(numerator="11", denominator="5")
    assert answer["unit"] == "percentage_points"
    q = q.model_copy(
        update=dict(
            right=SourceCell(row_id=rows["c"], column_id=cols["B"]), difference_mode="relative_percent"
        )
    )
    assert (
        planner.run(store, q, compare=True)["execution"]["answer"]["arithmetic_status"]
        == "undefined_zero_reference"
    )


def test_source_generation_query_and_paper_bindings(relation):
    store, catalog, planner, cols, rows, _, data = relation
    q = SourceTableQuery(paper_id="p", table_indices=[0], columns=[cols["A"]], rows=[rows["z-a"]])
    candidate = planner.choose(store, q)["candidates"][0]
    with pytest.raises(ValueError, match="another query"):
        planner.execute(store, q.model_copy(update=dict(rows=[rows["a-b"]])), candidate)
    other = next(c["id"] for c in catalog.columns.values() if c["paper_id"] == "other-paper")
    with pytest.raises(ValueError, match="outside the declared paper"):
        planner.choose(store, q.model_copy(update=dict(columns=[other])))
    changed = copy.deepcopy(data)
    changed["entities"]["paper"][0]["title"] = "new generation"
    with pytest.raises(ValueError, match="another observation generation"):
        SourceTableCatalog(changed).bind(store)
    described = json.dumps(catalog.describe("p"))
    assert '"raw_value"' not in described and '"value"' not in described


def test_duplicate_claims_are_explicit_and_never_silently_averaged(tmp_path):
    data = fixture_data(duplicate=True)
    Store.build(
        tmp_path / "db", [Observation.model_validate(o) for o in data["observations"]], data["entities"]
    )
    c = SourceTableCatalog(data)
    p = SourceTablePlanner(c, CostModel([0.01, 0.001, 0.002, 0.001, 0.0001, 0.0001, 0.001]))
    cid = next(x["id"] for x in c.columns.values() if x["reporting_group"] == "group-a")
    rid = c.observations["z-a"]["row_id"]
    q = SourceTableQuery(paper_id="p", table_indices=[0], columns=[cid], rows=[rid])
    with Store(tmp_path / "db") as store:
        cell = p.run(store, q, compare=True)["execution"]["rows"][0]["cells"][cid]
        assert cell["status"] == "ambiguous_multiple_claims" and len(cell["claims"]) == 2
        with pytest.raises(ValueError, match="Ambiguous rank cell"):
            p.choose(store, q.model_copy(update=dict(operation="rank", rank_column=cid)))
        q = q.model_copy(
            update=dict(
                operation="difference",
                left=SourceCell(row_id=rid, column_id=cid),
                right=SourceCell(row_id=rid, column_id=cid),
            )
        )
        with pytest.raises(ValueError, match="multiple claims"):
            p.run(store, q)


def test_uncalibrated_composition_is_explicit_and_fitted_costs_are_nonnegative(relation):
    store, _, planner, cols, rows, _, _ = relation
    q = SourceTableQuery(paper_id="p", table_indices=[0], columns=[cols["A"]], rows=[rows["z-a"]])
    explain = planner.choose(store, q)
    assert explain["fallback"] and all(c["estimated_ms"] is None for c in explain["candidates"])
    samples = [planner.execute(store, q, c) for c in explain["candidates"]]
    model = CompositionCosts.fit(samples)
    assert set(model.as_dict()) == set(OUTER_FEATURES) and min(model.as_dict().values()) >= 0
    planner.composition = model
    explain = planner.choose(store, q)
    assert explain["fallback"] is None
    assert explain["selected"] == min(explain["candidates"], key=lambda c: c["estimated_ms"])["strategy"]


def test_paper_level_question_resolves_without_table_number_and_uses_root_schema(relation, tmp_path):
    from evidence_planner.source_table_runtime import interpret_table

    store, catalog, planner, cols, rows, sql, data = relation
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "data.json").write_text(json.dumps(data))
    (tmp_path / "artifacts/automatic-corpus.json").write_text(json.dumps({"dataset": "data.json"}))
    app = {"datasets": {}, "papers": [{"paper_id": "p", "title": "DemoBench"}]}
    query = SourceTableQuery(
        paper_id="p", table_indices=[0], columns=[cols["A"]], operation="rank", rank_column=cols["A"], k=1
    )

    class Provider:
        def __init__(self, **kwargs):
            pass

        def request(self, endpoint, payload, **kwargs):
            schema = payload["response_format"]["json_schema"]["schema"]
            assert "SourceCell" in schema["$defs"]
            assert "$defs" not in schema["properties"]["query"]["anyOf"][0]
            assert schema["properties"]["query"]["anyOf"][0]["properties"]["agent_kind"]["enum"] == [
                "machine"
            ]
            user = json.loads(payload["messages"][1]["content"])
            assert {t["index"] for t in user["requested_tables"]} == {0, 1}
            assert all("column_ids" in r and "agent_kinds" in r for r in user["catalog"]["rows"])
            assert not any("value" in c for c in user["catalog"]["columns"])
            return {
                "response": {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps({"query": query.model_dump(), "clarification": None})
                            },
                        }
                    ]
                },
                "elapsed_ms": 1,
                "replayed": False,
            }

        def close(self):
            pass

    intent = interpret_table("What is the best score in DemoBench?", app, planner, tmp_path, Provider)
    assert intent["kind"] == "source_table"
    assert intent["request"]["query"] == query.model_dump()
    result = planner.run(store, query, compare=True)
    assert result["execution"]["rows"][0]["cells"][cols["A"]]["claims"][0]["id"] == "star"
    assert interpret_table("Find scores above 10 in DemoBench.", app, planner, tmp_path, Provider) is None
