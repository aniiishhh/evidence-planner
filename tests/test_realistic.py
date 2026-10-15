import copy
import hashlib

import pytest

from evidence_planner.dataset_audit import audit
from evidence_planner.datasets import pilot
from evidence_planner.models import Query
from evidence_planner.realistic import description_records, descriptions, fit_profile, generate, nested_subset
from evidence_planner.storage import Store, dumps


def source_profile():
    rows, entities = pilot()
    for i, paper in enumerate(entities["paper"]):
        paper["split"] = "evaluation" if i == 0 else "development"
    return fit_profile(rows, entities)


def test_profile_excludes_evaluation_and_refuses_unassigned_or_mock_sources():
    rows, entities = pilot()
    for paper in entities["paper"]:
        paper["split"] = "evaluation"
    entities["paper"][0]["split"] = "development"
    p = fit_profile(rows, entities)
    assert p["source_papers"] == [entities["paper"][0]["id"]]
    assert all(c["paper_id"] == p["source_papers"][0] for t in p["paper_templates"] for c in t["claims"])
    assert p["excluded_evaluation_observations"] > 0
    entities["paper"][0]["split"] = None
    with pytest.raises(ValueError, match="explicit"):
        fit_profile(rows, entities)
    with pytest.raises(ValueError, match="mock"):
        fit_profile([rows[0].model_copy(update={"synthetic": True})], entities)


def test_fictional_graph_and_nested_values_are_reproducible_and_source_shaped(tmp_path):
    p = source_profile()
    rows, entities = generate(p, n=2000, seed=71)
    again, related = generate(p, n=2000, seed=71)
    assert dumps([r.model_dump() for r in rows]) == dumps([r.model_dump() for r in again])
    assert entities == related
    assert len(rows) == 2000 and all(r.synthetic and r.paper_id.startswith("sim-71-") for r in rows)
    assert all(r.origin == "generated_source_informed" for r in rows)
    assert audit(rows, entities)["conflict_groups"] > 0
    assert len({r.result_identity for r in rows}) < len(rows)
    subset, graph = nested_subset(rows, entities, 1000)
    assert [r.model_dump() for r in subset] == [r.model_dump() for r in rows[:1000]]
    audit(subset, graph)
    # Prefix size cannot split a paired conflict into a false independent result.
    for c in graph["source_conflict"]:
        assert sum(r.conflict_group == c["id"] for r in subset) == 2
    Store.build(tmp_path / "rocks", subset, graph)
    with Store(tmp_path / "rocks") as store:
        first = subset[0]
        store.validate(Query(metric_id=first.metric_id, comparison_scope=first.comparison_scope))
    for cfg in entities["method_configuration"]:
        assert cfg["description"].startswith("Fictional method.")
        assert cfg["method_id"].startswith("sim-71-") and cfg["model_id"].startswith("sim-71-")
    assert set(r.raw_unit for r in rows) <= set(p["raw_unit_counts"])
    assert {r["configuration_id"] for r in description_records(entities)} == {
        c["id"] for c in entities["method_configuration"]
    }
    altered = copy.deepcopy(p)
    altered["paper_templates"][0]["claims"][0]["value"] = 99999
    with pytest.raises(ValueError, match="hash"):
        generate(altered, n=1000)


def test_behavior_truth_is_consistent_with_descriptions_and_inputs_are_diverse():
    variants = descriptions()
    assert len(variants) == len({v["description"] for v in variants}) == 384
    assert {v["hierarchical"] for v in variants} == {True, False, None}
    assert len({hashlib.sha256(v["description"].encode()).hexdigest() for v in variants}) == 384
    for v in variants:
        if v["hierarchical"] is None:
            assert "unspecified" in v["description"] or "does not establish" in v["description"]


def test_nested_graph_audit_rejects_broken_run_and_comparison_links():
    rows, entities = generate(source_profile(), n=1000, seed=82)
    broken = copy.deepcopy(entities)
    broken["experiment_run"][0]["configuration_id"] = "missing-configuration"
    with pytest.raises(ValueError, match="experiment_run.configuration_id"):
        audit(rows, broken)
    broken = copy.deepcopy(entities)
    broken["evidence"][0]["run_id"] = "missing-run"
    with pytest.raises(ValueError, match="evidence run"):
        audit(rows, broken)
    broken = copy.deepcopy(entities)
    broken["comparison_scope"] = []
    with pytest.raises(ValueError, match="comparison scope"):
        audit(rows, broken)
