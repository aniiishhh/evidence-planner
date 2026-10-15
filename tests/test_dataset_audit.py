import copy

import pytest

from evidence_planner.dataset_audit import audit, nested_controlled_subset
from evidence_planner.datasets import synthetic
from evidence_planner.storage import Store


def test_nested_scales_preserve_values_relations_and_complete_conflicts(tmp_path):
    rows, entities = synthetic(seed=137, n=10000)
    original = {r.id: r.model_dump() for r in rows}
    small, related = nested_controlled_subset(rows, entities, 1000)
    medium, _ = nested_controlled_subset(rows, entities, 5000)
    full, _ = nested_controlled_subset(rows, entities, 10000)
    assert len(small) == 1000 and len(medium) == 5000 and len(full) == 10000
    assert {r.id for r in small} <= {r.id for r in medium} <= {r.id for r in full}
    assert all(r.model_dump() == original[r.id] for r in small)
    assert len(related["method_configuration"]) == 50
    assert len({r.comparison_scope for r in small}) == 5
    Store.build(tmp_path / "nested", small, related)  # Independent storage FK/conflict validation.
    with Store(tmp_path / "nested") as store:
        assert len(store.stats) == 40
    summary = audit(rows, entities)
    regimes = {r["scope"]: r for r in summary["success_filter_regimes"]}
    assert regimes["mock-0"]["vision_score_pearson"] > 0
    assert regimes["mock-1"]["vision_score_pearson"] < 0
    assert summary["unique_configuration_descriptions"] < len(entities["method_configuration"])


def test_audit_rejects_mixed_namespaces_and_false_conflict_identity():
    rows, entities = synthetic(seed=510, n=1000)
    invalid = list(rows)
    invalid[0] = invalid[0].model_copy(update={"synthetic": False})
    with pytest.raises(ValueError, match="cannot mix"):
        audit(invalid, entities)
    invalid = list(rows)
    index = next(i for i, r in enumerate(rows) if r.conflict)
    invalid[index] = invalid[index].model_copy(update={"result_identity": "different-result"})
    with pytest.raises(ValueError, match="inconsistent reports of one result"):
        audit(invalid, entities)
    broken = copy.deepcopy(entities)
    broken["evidence"][0]["paper_id"] = "another-paper"
    with pytest.raises(ValueError, match="different source paper"):
        audit(rows, broken)


def test_nested_adapter_refuses_unrecognized_fanout_instead_of_cutting_conflicts():
    rows, entities = synthetic(seed=511, n=1000)
    with pytest.raises(ValueError, match="complete twenty-claim"):
        nested_controlled_subset(rows[:-1], entities, 500)
