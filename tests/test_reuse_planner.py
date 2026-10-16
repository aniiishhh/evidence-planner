import math

import pytest

from evidence_planner.datasets import synthetic
from evidence_planner.engine import UnifiedPlanner
from evidence_planner.executor import execute
from evidence_planner.models import Query
from evidence_planner.planner import CostModel
from evidence_planner.reuse import available, key, materialize, materialize_rollup, populate_cache
from evidence_planner.reuse_planner import ReuseCosts, ReusePlanner, probe_entries
from evidence_planner.storage import Store


def test_weighted_disjoint_rollup_and_coverage_rejections(tmp_path):
    rows, entities = synthetic(seed=419, n=1000)
    kinds = {
        c["id"]: "human" if i == 0 else "unknown" if i == 1 else "machine"
        for i, c in enumerate(entities["method_configuration"])
    }
    for c in entities["method_configuration"]:
        c["agent_kind"] = kinds[c["id"]]
    rows = [r.model_copy(update={"agent_kind": kinds[r.configuration_id]}) for r in rows]
    Store.build(tmp_path / "rollup", rows, entities)
    parent = Query(
        comparison_scope="mock-0", metric_id="success", operation="aggregate", aggregate="mean", filters={}
    )
    with Store(tmp_path / "rollup") as store:
        children = [
            parent.model_copy(update={"filters": {"agent_kind": v}})
            for v in sorted(store.stats[store.group(parent)]["counts"]["agent_kind"])
        ]
        parts = [materialize(store, q) for q in children]
        assert len(children) == 3
        with pytest.raises(ValueError, match="complete generation domain"):
            materialize_rollup(store, parent, children=children[:-1])
        with pytest.raises(ValueError, match="disjoint"):
            materialize_rollup(store, parent, children=children + children[:1])
        with pytest.raises(ValueError, match="filter policy"):
            materialize_rollup(
                store, parent.model_copy(update={"include_conflicts": True}), children=children
            )
        rolled = materialize_rollup(store, parent, children=iter(children))
        assert rolled["population_work"]["scanned"] == 0
        assert rolled["population_work"]["fetches"] == 3
        naive = sum(p["statistics"]["mean"] for p in parts) / len(parts)
        assert not math.isclose(naive, rolled["statistics"]["mean"])
        for agg in ("count", "sum", "mean", "min", "max"):
            q = parent.model_copy(update={"aggregate": agg})
            got, reference = execute(store, q, "P11"), execute(store, q, "P04")
            assert got.value == pytest.approx(reference.value)
            assert got.witness_ids == reference.witness_ids


def test_planning_probes_are_scoped_and_payload_costs_can_reject_reuse(tmp_path):
    rows, entities = synthetic(seed=619, n=1000)
    Store.build(tmp_path / "reuse", rows, entities)
    q = Query(comparison_scope="mock-1", metric_id="success", filters={"modality": "vision"}, k=5)
    base = UnifiedPlanner(numerical=CostModel([0.01, 0.001, 0.004, 0.001, 0.001, 0.001, 0.001]))
    with Store(tmp_path / "reuse") as store:
        populate_cache(store, q, execute(store, q, "P04"))
        with probe_entries(store) as probes:
            assert available(store, q, "P12")
            assert available(store, q, "P12")
            assert len(probes) == 1
        assert not hasattr(store, "_reuse_probes")
        costly = ReusePlanner.from_base(base, ReuseCosts({"P11": [10000, 0], "P12": [10000, 0]}))
        explain = costly.explain(q, store=store)
        assert explain["selected"] != "P12"
        cache = next(c for c in explain["candidates"] if c["plan"] == "P12")
        assert cache["estimated_ms"] == 10000
        assert cache["estimated_work"]["bytes_read"] == len(store.db[key(store, q, "query-cache")])
        assert explain["reuse_probes"]["lookups"] == 1
        cheap = ReusePlanner.from_base(base, ReuseCosts({"P11": [0.00001, 0], "P12": [0.00001, 0]}))
        assert cheap.run(q, store=store)["execution"]["plan"] == "P12"
        # No probe result survives the preparation context or a population change.
        absent = q.model_copy(update={"k": 6})
        assert "P12" not in [c["plan"] for c in cheap.explain(absent, store=store)["candidates"]]
        populate_cache(store, absent, execute(store, absent, "P04"))
        assert cheap.explain(absent, store=store)["selected"] == "P12"


def test_reuse_cost_fit_is_plan_specific_and_rejects_unmeasured_zero():
    rows = [
        {"plan": p, "payload_bytes": n, "elapsed_ms": a + n * b}
        for p, a, b in [("P11", 0.02, 1e-6), ("P12", 0.04, 2e-6)]
        for n in (100, 1000, 5000)
    ]
    model = ReuseCosts.fit(rows)
    assert model.predict("P11", 2000) == pytest.approx(0.022)
    assert model.predict("P12", 2000) == pytest.approx(0.044)
    with pytest.raises(ValueError):
        ReuseCosts({"P11": [0, 0], "P12": [0, 0]})
    with pytest.raises(ValueError):
        ReuseCosts.fit([])
