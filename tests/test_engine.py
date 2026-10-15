import math
import random

import pytest
from pydantic import ValidationError

from evidence_planner.datasets import pilot, synthetic
from evidence_planner.executor import execute
from evidence_planner.models import PLANS, ComparisonScope, Observation, Query
from evidence_planner.planner import CostModel, choose
from evidence_planner.storage import Store, score_key


@pytest.fixture
def dataset(tmp_path):
    rows, entities = synthetic(seed=42, n=1000)
    path = tmp_path / "rocks"
    Store.build(path, rows, entities)
    with Store(path) as store:
        yield rows, entities, store


def expected(rows, q):
    # Separate in-memory reference: no production matches/rank/scan helpers.
    eligible = [
        r
        for r in rows
        if r.comparison_scope == q.comparison_scope
        and r.metric_id == q.metric_id
        and (not r.conflict or q.include_conflicts)
        and all(getattr(r, f) == v for f, v in q.filters.items())
    ]
    if q.operation == "topk":
        return [
            r.id
            for r in sorted(eligible, key=lambda r: ((-1 if q.direction == "higher" else 1) * r.value, r.id))[
                : q.k
            ]
        ]
    values = [r.value for r in eligible]
    return {
        "count": lambda: len(values),
        "sum": lambda: math.fsum(values),
        "mean": lambda: math.fsum(values) / len(values) if values else None,
        "min": lambda: min(values) if values else None,
        "max": lambda: max(values) if values else None,
    }[q.aggregate]()


def test_paths_unseen_queries(dataset):
    rows, _, store = dataset
    rng = random.Random(777)
    for _ in range(90):
        q = Query(
            metric_id=rng.choice(["success", "latency", "tokens", "cost"]),
            comparison_scope=f"mock-{rng.randrange(5)}",
            k=rng.choice([1, 7, 1000]),
            filters=rng.choice(
                [
                    {},
                    {"modality": "vision"},
                    {"modality": "text", "agent_kind": "machine"},
                    {"modality": "absent"},
                    {"configuration_id": "absent"},
                ]
            ),
            direction=rng.choice(["higher", "lower"]),
            include_conflicts=rng.choice([True, False]),
            operation=rng.choice(["topk", "aggregate"]),
            aggregate=rng.choice(["count", "sum", "mean", "min", "max"]),
        )
        want = expected(rows, q)
        for pid, p in PLANS.items():
            if not p.supports(q):
                continue
            result = execute(store, q, pid)
            assert (result.ids if q.operation == "topk" else result.value) == want


def test_adaptive_preserves_matches(dataset):
    rows, _, store = dataset
    for scope in range(5):
        for direction in ("higher", "lower"):
            q = Query(
                metric_id="success",
                comparison_scope=f"mock-{scope}",
                k=7,
                direction=direction,
                filters={"modality": "vision"},
            )
            got = execute(store, q, "P03", adaptive_budget=2)
            assert got.ids == expected(rows, q)


def test_scope_contracts_and_inapplicable_plan(dataset):
    _, _, store = dataset
    with pytest.raises(ValidationError):
        Query(metric_id="success")
    with pytest.raises(ValidationError):
        Query(metric_id="success", reporting_group="x", comparison_scope="x")
    with pytest.raises(ValidationError):
        Query(metric_id="success", reporting_group="x", filters={"unrecognized": "v"})
    with pytest.raises(ValidationError):
        ComparisonScope(
            id="x",
            benchmark_id="wa",
            task_set_id=None,
            evaluator_revision=None,
            protocol_id=None,
            verified=True,
        )
    with pytest.raises(ValueError, match="unverified"):
        execute(store, Query(metric_id="success", comparison_scope="unknown"), "P01")
    with pytest.raises(ValueError, match="not applicable"):
        execute(store, Query(metric_id="success", comparison_scope="mock-0", operation="aggregate"), "P03")


def test_pilot_conflict_and_scope(tmp_path):
    rows, entities = pilot()
    Store.build(tmp_path / "pilot", rows, entities)
    with Store(tmp_path / "pilot") as store:
        for ctx in entities["reporting_group"]:
            for metric in entities["metric"]:
                q = Query(metric_id=metric["id"], reporting_group=ctx["id"], k=100)
                if store.group(q) not in store.stats:
                    continue
                results = [execute(store, q, p).ids for p in PLANS]
                assert all(r == results[0] for r in results)
                assert all(not next(r for r in rows if r.id == oid).conflict for oid in results[0])
        with pytest.raises(ValueError):
            execute(store, Query(metric_id="success", comparison_scope="wa-main"), "P01")


def test_ties_negative_scores_and_unusual_identifiers(tmp_path):
    rows, entities = synthetic(seed=1, n=1000)
    first = rows[0]
    special = [
        first.model_copy(
            update={
                "id": oid,
                "value": v,
                "raw_value": str(v),
                "raw_unit": first.unit,
                "normalization_factor": "1",
                "printed_decimal_places": len(str(v).partition(".")[2]),
                "conflict": False,
                "conflict_group": None,
            }
        )
        for oid, v in [("z", 0.0), ("a/b", -0.0), ("é", -10.0), (" ", 2.0), ("A", 2.0), ("a%", 2.0)]
    ]
    Store.build(tmp_path / "special", special, entities)
    with Store(tmp_path / "special") as store:
        for direction in ("higher", "lower"):
            q = Query(
                metric_id=first.metric_id,
                comparison_scope=first.comparison_scope,
                filters={},
                k=20,
                direction=direction,
            )
            for pid in PLANS:
                assert execute(store, q, pid).ids == expected(special, q)
    for v in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            Observation.model_validate(dict(first.model_dump(), value=v))
    assert sorted([-100, -0.1, 0, 3, 100], key=lambda v: score_key(v, "lower")) == [-100, -0.1, 0, 3, 100]


def test_generation_guards_and_reopen(tmp_path):
    rows, entities = synthetic(seed=1, n=1000)
    path = tmp_path / "gen"
    Store.build(path, rows, entities)
    with pytest.raises(FileExistsError):
        Store.build(path, rows, entities)
    with pytest.raises(ValueError, match="Duplicate"):
        Store.build(tmp_path / "dupe", [rows[0], rows[0]], entities)
    with pytest.raises(ValueError, match="Dangling"):
        Store.build(tmp_path / "dangling", [rows[0].model_copy(update={"paper_id": "missing"})], entities)
    with Store(path) as store:
        assert store.get(rows[0].id)
    with Store(tmp_path / "partial", building=True):
        pass
    with pytest.raises(ValueError, match="incomplete"):
        Store(tmp_path / "partial")


def test_cost_planner_uses_rank_distribution(dataset):
    _, _, store = dataset
    model = CostModel([0.02, 0.001, 0.005, 0.002, 0.0001, 0.001, 0.01])
    a = Query(metric_id="success", comparison_scope="mock-0", k=1, filters={"modality": "vision"})
    b = a.model_copy(update={"comparison_scope": "mock-1"})
    assert choose(store, a, model)["selected"] != choose(store, b, model)["selected"]


def test_extrema_use_correct_index_direction_and_one_match_proof(dataset):
    rows, _, store = dataset
    for operation in ("min", "max"):
        query = Query(
            comparison_scope="mock-0",
            metric_id="success",
            operation="aggregate",
            aggregate=operation,
            direction="higher" if operation == "min" else "lower",
            k=99,
            filters={},
            include_conflicts=True,
        )
        want = expected(rows, query)
        for plan in ("P01", "P02", "P03", "P04"):
            result = execute(store, query, plan)
            assert result.value == want and result.ids == []
            assert result.witness_ids == [
                min(
                    r.id
                    for r in rows
                    if r.comparison_scope == query.comparison_scope
                    and r.metric_id == query.metric_id
                    and r.value == want
                )
            ]
            if plan in ("P03", "P04"):
                assert result.work.scanned == 1
                assert "score index established" in result.coverage_reason
        model = CostModel([0.01, 0.002, 0.004, 0.001, 0.001, 0.001, 0.001])
        explain = choose(store, query, model)
        assert explain["selected"] in ("P03", "P04")
        for candidate in explain["candidates"]:
            if candidate["plan"] in ("P03", "P04"):
                assert candidate["estimated_work"]["scanned"] == 1
                assert candidate["ordered_requirement"]["qualifying_rows"] == 1


def test_score_scan_aggregate_eligibility_and_empty_extrema(dataset):
    rows, _, store = dataset
    for operation in ("count", "sum", "mean"):
        query = Query(
            comparison_scope="mock-0", metric_id="success", operation="aggregate", aggregate=operation
        )
        assert not PLANS["P03"].supports(query)
        with pytest.raises(ValueError, match="not applicable"):
            execute(store, query, "P03")
    for operation in ("min", "max"):
        query = Query(
            comparison_scope="mock-0",
            metric_id="success",
            operation="aggregate",
            aggregate=operation,
            filters={"modality": "absent"},
        )
        for plan in ("P01", "P02", "P03", "P04"):
            result = execute(store, query, plan)
            assert result.value is None
            assert result.witness_ids == []
            assert "score index established" not in result.coverage_reason


def test_per_group_statistics_load_exactly_and_legacy_layout_remains_readable(tmp_path):
    import json

    from evidence_planner.storage import dumps

    rows, entities = synthetic(seed=517, n=1000)
    target = tmp_path / "statistics"
    Store.build(target, rows, entities)
    with Store(target) as store:
        expected = store.stats
        assert store.db[b"meta/stats_layout"] == b"per-group-v1"
        assert json.loads(store.db[b"meta/stats"])["groups"] == len(expected)
        assert len(list(store.scan(b"statistics/"))) == len(expected)
        # Simulate the original physical metadata layout without altering rows.
        store.db[b"meta/stats"] = dumps(expected)
        del store.db[b"meta/stats_layout"]
    with Store(target) as legacy:
        assert legacy.stats == expected
        assert execute(legacy, Query(metric_id="success", comparison_scope="mock-0"), "P04").ids


def test_incomplete_group_statistics_directory_is_rejected(tmp_path):
    rows, entities = synthetic(seed=518, n=1000)
    target = tmp_path / "incomplete-statistics"
    Store.build(target, rows, entities)
    with Store(target) as store:
        key, _ = next(store.scan(b"statistics/"))
        del store.db[key]
    with pytest.raises(ValueError, match="Incomplete per-group statistics"):
        Store(target)
