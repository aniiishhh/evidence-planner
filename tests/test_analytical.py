"""Independent SQL selection and decimal arithmetic checks for new operators."""

import base64
import json
import math
import random
import sqlite3
from decimal import Decimal, localcontext

import pytest
from pydantic import ValidationError

from evidence_planner.analytical_access import ANALYTICAL_PLANS, execute_analytical
from evidence_planner.analytical_contracts import AnalyticalQuery, Operand, ValueBounds
from evidence_planner.datasets import synthetic
from evidence_planner.storage import Store


@pytest.fixture
def analytical(tmp_path):
    rows, entities = synthetic(seed=173, n=1000)
    template = rows[0]
    # Prefix identifiers, escaped scan keys, Unicode and exact boundary ties.
    values = [
        (-10.0, "a/b"),
        (-0.0, "a"),
        (0.0, "a\0"),
        (2.0, "é"),
        (2.0, "é/x"),
        (math.nextafter(2.0, math.inf), "%"),
        (1e16, "large"),
        (1.0, "small"),
        (-1e16, "negative"),
    ]
    extra = [
        template.model_copy(
            update={
                "id": oid,
                "value": v,
                "raw_value": format(Decimal(str(v)), "f"),
                "normalization_factor": "1",
                "raw_unit": template.unit,
                "printed_decimal_places": max(0, -Decimal(str(v)).as_tuple().exponent),
                "conflict": False,
                "conflict_group": None,
            }
        )
        for v, oid in values
    ]
    rows = rows + extra
    Store.build(tmp_path / "rocks", rows, entities)
    sql = sqlite3.connect(":memory:")
    sql.execute(
        "create table claims(id text, value real, scope text, metric text, modality text, agent_kind text, configuration_id text, conflict integer)"
    )
    sql.executemany(
        "insert into claims values(?,?,?,?,?,?,?,?)",
        [
            (
                r.id,
                r.value,
                r.comparison_scope,
                r.metric_id,
                r.modality,
                r.agent_kind,
                r.configuration_id,
                int(r.conflict),
            )
            for r in rows
        ],
    )
    with Store(tmp_path / "rocks") as store:
        yield store, sql, rows, template
    sql.close()


def sql_rows(sql, query):
    clauses = ["scope=?", "metric=?"]
    args = [query.comparison_scope, query.metric_id]
    if not query.include_conflicts:
        clauses.append("conflict=0")
    for k, v in query.filters.items():
        clauses.append(f"{k}=?")
        args.append(v)
    if query.bounds:
        for field, op in [("lower", ">"), ("upper", "<")]:
            bound = getattr(query.bounds, field)
            if bound is not None:
                clauses.append(
                    "value" + op + ("=" if getattr(query.bounds, field + "_inclusive") else "") + "?"
                )
                args.append(float(bound))
    return sql.execute(
        "select id,value from claims where "
        + " and ".join(clauses)
        + (" order by value desc,id asc" if query.direction == "higher" else " order by value asc,id asc"),
        args,
    ).fetchall()


def test_bounded_paths_sql_and_arithmetic(analytical):
    store, sql, _, _ = analytical
    rng = random.Random(284)
    for _ in range(85):
        lo, hi = sorted(
            rng.sample([-11, -0.0, 0.0, 2.0, math.nextafter(2.0, math.inf), 20, 60, 100, 1e16], 2)
        )
        q = AnalyticalQuery(
            metric_id=rng.choice(["success", "cost", "tokens"]),
            comparison_scope=f"mock-{rng.randrange(5)}",
            operation=rng.choice(["range", "topk", "aggregate"]),
            aggregate=rng.choice(["count", "sum", "mean", "min", "max"]),
            bounds={
                "lower": lo,
                "upper": hi,
                "lower_inclusive": rng.choice([True, False]),
                "upper_inclusive": rng.choice([True, False]),
            },
            direction=rng.choice(["higher", "lower"]),
            k=4,
            page_size=3,
            filters=rng.choice(
                [{}, {"modality": "vision"}, {"agent_kind": "machine"}, {"modality": "absent"}]
            ),
        )
        expected = sql_rows(sql, q)
        for plan in ANALYTICAL_PLANS:
            got = execute_analytical(store, q, plan)
            if q.operation in ("range", "topk"):
                limit = q.k if q.operation == "topk" else q.page_size
                assert got["ids"] == [r[0] for r in expected[:limit]]
                assert got["has_more"] == (q.operation == "range" and len(expected) > limit)
            else:
                with localcontext() as context:
                    context.prec = 100
                    values = [Decimal(str(r[1])) for r in expected]
                    want = {
                        "count": lambda: Decimal(len(values)),
                        "sum": lambda: sum(values, Decimal(0)),
                        "mean": lambda: sum(values) / len(values) if values else None,
                        "min": lambda: min(values) if values else None,
                        "max": lambda: max(values) if values else None,
                    }[q.aggregate]()
                    assert (got.get("decimal_value") is None) == (want is None)
                    if want is not None:
                        assert abs(Decimal(got["decimal_value"]) - want) <= max(
                            abs(want), Decimal(1)
                        ) * Decimal("1e-33")


@pytest.mark.parametrize("direction", ["higher", "lower"])
def test_pages_ties_and_cursor_binding(analytical, direction):
    store, sql, _, template = analytical
    q = AnalyticalQuery(
        metric_id=template.metric_id,
        comparison_scope=template.comparison_scope,
        bounds={"lower": -1e17, "upper": 1e17},
        direction=direction,
        page_size=1,
    )
    want = [r[0] for r in sql_rows(sql, q)]
    for plan in ANALYTICAL_PLANS:
        seen, first_cursor = [], None
        current = q
        while True:
            page = execute_analytical(store, current, plan)
            seen.extend(page["ids"])
            first_cursor = first_cursor or page["next_cursor"]
            if not page["has_more"]:
                assert page["next_cursor"] is None
                break
            current = q.model_copy(update={"after": page["next_cursor"]})
        assert seen == want
        assert len(seen) == len(set(seen))
        for update in (
            {"direction": "lower" if direction == "higher" else "higher"},
            {"page_size": 2},
            {"filters": {"modality": "vision"}},
            {"bounds": ValueBounds(lower=1)},
            {"comparison_scope": "mock-1" if q.comparison_scope != "mock-1" else "mock-2"},
        ):
            with pytest.raises(ValueError, match="cursor"):
                execute_analytical(store, q.model_copy(update=dict(update, after=first_cursor)), plan)
        token = json.loads(base64.urlsafe_b64decode(first_cursor + "=" * (-len(first_cursor) % 4)))
        for field, value in [("generation", "bad"), ("id", "missing"), ("value", 1234), ("value", True)]:
            modified = dict(token, **{field: value})
            cursor = base64.urlsafe_b64encode(json.dumps(modified).encode()).decode().rstrip("=")
            with pytest.raises(ValueError, match="cursor"):
                execute_analytical(store, q.model_copy(update={"after": cursor}), plan)


def test_difference_units_operands_cancellation_and_undefined(analytical):
    store, _, rows, template = analytical
    q = AnalyticalQuery(
        metric_id=template.metric_id,
        comparison_scope=template.comparison_scope,
        operation="difference",
        left={"observation_id": "large"},
        right={"observation_id": "negative"},
    )
    for plan in ANALYTICAL_PLANS:
        result = execute_analytical(store, q, plan)
        assert result["exact_rational"] == {"numerator": "20000000000000000", "denominator": "1"}
        assert set(result["ids"]) == {"large", "negative"}
        assert result["arithmetic_status"] == "defined"
        zero = q.model_copy(
            update={"difference_mode": "relative_percent", "right": Operand(observation_id="a")}
        )
        assert execute_analytical(store, zero, plan)["arithmetic_status"] == "undefined_zero_reference"
        ambiguous = q.model_copy(
            update={"left": Operand(filters={"configuration_id": template.configuration_id})}
        )
        with pytest.raises(ValueError, match="matches .* claims"):
            execute_analytical(store, ambiguous, plan)
        empty = q.model_copy(update={"left": Operand(filters={"modality": "missing"}, aggregate="mean")})
        assert execute_analytical(store, empty, plan)["arithmetic_status"] == "undefined_empty_operand"
        missing = q.model_copy(update={"left": Operand(observation_id="missing")})
        with pytest.raises(ValueError):
            execute_analytical(store, missing, plan)
    # Exact summation survives cancellation independently of physical traversal order.
    aggregate = AnalyticalQuery(
        metric_id=template.metric_id,
        comparison_scope=template.comparison_scope,
        operation="aggregate",
        aggregate="sum",
        bounds={"lower": -1e17, "upper": 1e17},
    )
    results = [execute_analytical(store, aggregate, p)["exact_rational"] for p in ANALYTICAL_PLANS]
    assert all(r == results[0] for r in results)


def test_bound_contract_and_unit_conversion(analytical):
    store, _, _, _ = analytical
    for value in (True, float("nan"), float("inf"), "0.1234567890123456789", "not a number"):
        with pytest.raises(ValidationError):
            ValueBounds(lower=value)
    with pytest.raises(ValidationError):
        ValueBounds(lower=3, upper=2)
    with pytest.raises(ValidationError):
        Operand(observation_id="id", filters={"modality": "vision"})
    q = AnalyticalQuery(
        metric_id="success", comparison_scope="mock-0", bounds={"lower": "0.5", "unit": "ratio"}
    )
    equivalent = q.model_copy(update={"bounds": ValueBounds(lower=50, unit="percent")})
    assert execute_analytical(store, q, "P04")["ids"] == execute_analytical(store, equivalent, "P01")["ids"]
    bad = q.model_copy(update={"bounds": ValueBounds(lower=0, unit="seconds")})
    with pytest.raises(ValueError, match="unit"):
        execute_analytical(store, bad, "P04")
    for direction in ("higher", "lower"):
        for plan in ANALYTICAL_PLANS:
            empty = q.model_copy(
                update={
                    "bounds": ValueBounds(lower=2, upper=2, lower_inclusive=False),
                    "direction": direction,
                }
            )
            assert execute_analytical(store, empty, plan)["ids"] == []


def test_literal_analytical_queries_and_api(analytical, tmp_path):
    from evidence_planner.planner import CostModel
    from evidence_planner.server import ExperimentAPI, RunRequest

    store, _, _, _ = analytical
    api = ExperimentAPI(
        {"mock": store},
        CostModel([0.1] * 7),
        tmp_path,
        provider_factory=lambda **_: pytest.fail("Literal query unexpectedly called a model"),
    )
    examples = [
        ("Find success rates between 20 and 60 percent in the frequent-top mock study.", "range"),
        ("Show the 3 highest success rates above 20% in the frequent-top mock study.", "topk"),
        ("How many success rates are at least 20 and below 60 in the frequent-top mock study?", "aggregate"),
        (
            "What is the difference between the highest and lowest success rates in the frequent-top mock study?",
            "difference",
        ),
    ]
    for question, operation in examples:
        intent = api.interpret({"question": question})
        assert intent["kind"] == "numerical"
        assert intent["request"]["query"]["operation"] == operation
        assert isinstance(RunRequest.model_validate(intent["request"]).query, AnalyticalQuery)
        result = api.run(intent["request"])
        assert result["reuse"]["status"] == "inapplicable_analytical_contract"
        assert set(result["actual"]) == set(ANALYTICAL_PLANS)
        assert result["selected_result"]["complete"]
    # A threshold must never be silently answered as a plain passage search.
    with pytest.raises(ValueError):
        api.interpret(
            {"question": "Find passages about success rates above 20% in the frequent-top mock study."}
        )


def test_offline_statistics_and_cost_fallback(analytical):
    from evidence_planner.analytical_planner import FEATURES, AnalyticalCosts, AnalyticalPlanner
    from evidence_planner.analytical_statistics import build_statistics, validate_statistics

    store, _, _, _ = analytical
    stats = build_statistics(store)
    validate_statistics(store, stats)
    q = AnalyticalQuery(metric_id="success", comparison_scope="mock-0", bounds={"lower": 20, "upper": 60})
    fallback = AnalyticalPlanner().run(q, store=store)
    assert fallback["explain"]["selected"] == "P01"
    assert all(c["estimated_ms"] is None for c in fallback["explain"]["candidates"])
    costs = AnalyticalCosts(dict.fromkeys(FEATURES, 0.01))
    planner = AnalyticalPlanner(costs, {stats["generation"]: stats})
    explain = planner.choose(store, q)
    assert explain["selected"] == min(explain["candidates"], key=lambda c: c["estimated_ms"])["plan"]
    assert 0 <= explain["estimated_population"]["eligible"] <= explain["estimated_population"]["interval"]
    with pytest.raises(ValueError, match="another generation"):
        validate_statistics(store, dict(stats, generation="changed"))


def test_literal_bounds_and_arithmetic_do_not_rewrite_logic(analytical, tmp_path):
    from evidence_planner.analytical_language import extract_bounds
    from evidence_planner.planner import CostModel
    from evidence_planner.server import ExperimentAPI

    b, _ = extract_bounds("at least 20 and above 30 and at most 60 and below 55 percent")
    assert b.lower == "3E+1" and not b.lower_inclusive
    assert b.upper == "55" and not b.upper_inclusive and b.unit == "percent"
    store, _, _, _ = analytical
    api = ExperimentAPI(
        {"mock": store},
        CostModel([0.1] * 7),
        tmp_path,
        provider_factory=lambda **_: pytest.fail("Unexpected model request"),
    )
    for prefix, mode in [
        ("relative difference", "relative_percent"),
        ("percentage difference", "relative_percent"),
        ("difference", "absolute"),
    ]:
        q = f"What is the {prefix} between the highest and lowest success rates in the frequent-top mock study?"
        intent = api.interpret({"question": q})
        assert intent["request"]["query"]["difference_mode"] == mode
    with pytest.raises(ValueError, match="OR"):
        api.interpret(
            {"question": "Find success rates above 20 or below 60 percent in the frequent-top mock study."}
        )
