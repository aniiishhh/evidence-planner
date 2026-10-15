import pytest

from evidence_planner.datasets import synthetic
from evidence_planner.executor import execute
from evidence_planner.models import Query
from evidence_planner.planner import CostModel, choose
from evidence_planner.reuse import available, materialize, populate_cache
from evidence_planner.storage import Store


def test_summary_policies_empty_populations_and_cache_generation(tmp_path):
    rows, entities = synthetic(seed=41, n=1000)
    Store.build(tmp_path / "rocks", rows, entities)
    q = Query(
        metric_id="success", comparison_scope="mock-0", operation="aggregate", filters={"modality": "vision"}
    )
    with Store(tmp_path / "rocks") as store:
        assert not available(store, q, "P11")
        with pytest.raises(ValueError):
            execute(store, q, "P11")
        summary = materialize(store, q)
        assert summary["population_work"]["scanned"] > 0
        for agg in ("mean", "count", "sum", "min", "max"):
            query = q.model_copy(update={"aggregate": agg})
            assert execute(store, query, "P11").value == execute(store, query, "P04").value
            if agg in ("min", "max"):
                assert execute(store, query, "P11").witness_ids == execute(store, query, "P04").witness_ids
        unknown = q.model_copy(update={"filters": {"modality": "missing"}})
        materialize(store, unknown)
        assert execute(store, unknown.model_copy(update={"aggregate": "mean"}), "P11").value is None
        top = q.model_copy(update={"operation": "topk", "k": 3})
        result = execute(store, top, "P03")
        populate_cache(store, top, result)
        assert execute(store, top, "P12").ids == result.ids
        assert not available(store, top.model_copy(update={"include_conflicts": True}), "P12")
        assert not available(store, top.model_copy(update={"k": 4}), "P12")
        with pytest.raises(ValueError):
            populate_cache(store, top.model_copy(update={"k": 4}), result)
        explanation = choose(store, top, CostModel([0.01, 0.001, 0.004, 0.001, 0.001, 0.001, 0.001]))
        assert explanation["selected"] == "P12"
        with pytest.raises(FileExistsError):
            populate_cache(store, top, result)
    # Same IDs, changed values and a new immutable generation never reuse old entries.
    modified = [
        r.model_copy(
            update={
                "value": r.value + 1,
                "raw_value": str(r.value + 1),
                "raw_unit": r.unit,
                "normalization_factor": "1",
                "printed_decimal_places": len(str(r.value + 1).partition(".")[2]),
            }
        )
        for r in rows
    ]
    Store.build(tmp_path / "new", modified, entities)
    with Store(tmp_path / "new") as store:
        assert not available(store, q, "P11")
        assert not available(store, top, "P12")
