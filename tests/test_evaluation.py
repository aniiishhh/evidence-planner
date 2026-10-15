import copy
import json
from pathlib import Path

import pytest

from evidence_planner.datasets import synthetic
from evidence_planner.evaluation import SQLReference, check_execution, compile_workload
from evidence_planner.executor import execute
from evidence_planner.models import Query
from evidence_planner.storage import Store


def protocol():
    return json.loads(Path("docs/evaluation/planner-protocol-v1.json").read_text())


def test_templates_and_limits_are_disjoint_and_compilation_ignores_values():
    p = protocol()
    rows, entities = synthetic(20261, 1000)
    calibration = compile_workload(rows, track="controlled", role="calibration", protocol=p)
    evaluation = compile_workload(rows, track="controlled", role="evaluation", protocol=p)
    assert {q["template"] for q in calibration}.isdisjoint(q["template"] for q in evaluation)
    assert set(p["calibration_k"]).isdisjoint(p["evaluation_k"])
    changed = [r.model_copy(update={"value": 999 - r.value}) for r in reversed(rows)]
    assert calibration == compile_workload(changed, track="controlled", role="calibration", protocol=p)
    assert len({q["id"] for q in calibration + evaluation}) == len(calibration) + len(evaluation)
    assert any("configuration_id" in q["query"]["filters"] for q in evaluation)
    assert all("configuration_id" not in q["query"]["filters"] for q in calibration)


def test_sql_reference_detects_wrong_answers_and_agrees_on_empty_aggregates(tmp_path):
    rows, entities = synthetic(811, 1000)
    Store.build(tmp_path / "rocks", rows, entities)
    oracle = SQLReference(rows, entities)
    try:
        with Store(tmp_path / "rocks") as store:
            for aggregate in ["count", "sum", "mean", "min", "max"]:
                q = Query(
                    comparison_scope="mock-0",
                    metric_id="success",
                    filters={"modality": "unavailable"},
                    operation="aggregate",
                    aggregate=aggregate,
                )
                r = execute(store, q, "P04").model_dump()
                expected = oracle.answer(q)
                check_execution(r, expected, q)
                bad = copy.deepcopy(r)
                bad["value"] = 1000
                with pytest.raises(RuntimeError, match="SQL disagreement"):
                    check_execution(bad, expected, q)
    finally:
        oracle.close()
