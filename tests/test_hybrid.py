import json

import pytest

from evidence_planner.datasets import synthetic
from evidence_planner.hybrid import HybridQuery, PredicateTable, hybrid_execute
from evidence_planner.models import Query, Work
from evidence_planner.storage import Store, dumps, prefix, segment


def test_ordering_dedup_joins_and_stale_decisions(tmp_path):
    rows, entities = synthetic(seed=101, n=1000)
    Store.build(tmp_path / "rocks", rows, entities)
    with Store(tmp_path / "rocks") as store:
        decisions = {
            r["id"]: "true" if r["semantic_truth"]["hierarchical"] else "false"
            for r in entities["method_configuration"]
        }
        # Missing decisions are excluded as unknown rather than interpreted as false source facts.
        decisions.pop(next(iter(decisions)))
        table = PredicateTable.build(
            store,
            tmp_path / "pred.json",
            predicate_id="hierarchy",
            generation="test",
            decisions=decisions,
            provenance="test generator truth",
        )
        for group in range(5):
            for direction in ("higher", "lower"):
                q = Query(
                    metric_id="success",
                    comparison_scope=f"mock-{group}",
                    direction=direction,
                    k=3,
                    filters={},
                )
                hq = HybridQuery(numerical=q, predicate_id="hierarchy", policy_generation="test")
                expected_rows = [
                    r
                    for r in rows
                    if r.comparison_scope == q.comparison_scope
                    and r.metric_id == "success"
                    and not r.conflict
                    and decisions.get(r.configuration_id) == "true"
                ]
                expected_rows.sort(key=lambda r: ((-1 if direction == "higher" else 1) * r.value, r.id))
                best = {}
                for r in expected_rows:
                    best.setdefault(r.configuration_id, r.id)
                want = list(best.values())[:3]
                for p in ("P09", "P10"):
                    for j in ("index_nested_loop", "hash_semijoin"):
                        result = hybrid_execute(store, hq, table, p, join=j)
                        assert result["ids"] == want
                        assert len(result["configuration_ids"]) == len(set(result["configuration_ids"]))
                        assert result["work"]["semantic_decisions"] <= len(entities["method_configuration"])
        cfg = next(iter(decisions))
        key = prefix("entity", "method_configuration") + segment(cfg)
        raw = json.loads(store.db[key])
        raw["description"] = "changed text"
        store.db[key] = dumps(raw)
        with pytest.raises(ValueError, match="Stale"):
            table.verify(store, cfg, Work())
        with pytest.raises(FileExistsError):
            PredicateTable.build(
                store,
                tmp_path / "pred.json",
                predicate_id="hierarchy",
                generation="test",
                decisions=decisions,
                provenance="test",
            )
