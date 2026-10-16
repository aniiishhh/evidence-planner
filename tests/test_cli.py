import json
import sys

from evidence_planner import cli
from evidence_planner.datasets import synthetic
from evidence_planner.engine import UnifiedPlanner
from evidence_planner.models import Query
from evidence_planner.planner import CostModel
from evidence_planner.reuse import materialize
from evidence_planner.reuse_planner import ReuseCosts, ReusePlanner
from evidence_planner.storage import Store


def test_cli_uses_common_runtime_reuse_costs_instead_of_zero_generic_cost(tmp_path, monkeypatch, capsys):
    rows, entities = synthetic(seed=716, n=1000)
    path = tmp_path / "cli"
    Store.build(path, rows, entities)
    q = Query(
        comparison_scope="mock-0", metric_id="latency", operation="aggregate", aggregate="mean", filters={}
    )
    with Store(path) as store:
        materialize(store, q)
    base = UnifiedPlanner(numerical=CostModel([0.01, 0.001, 0.004, 0.001, 0.001, 0.001, 0.001]))
    base.calibration_provenance = {"reuse": "test-calibration"}
    planner = ReusePlanner.from_base(base, ReuseCosts({"P11": [10000, 0], "P12": [10000, 0]}))
    monkeypatch.setattr(cli, "runtime_planner", lambda root: planner)
    monkeypatch.setattr(sys, "argv", ["evidence", "explain", json.dumps(q.model_dump()), "--db", str(path)])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["selected"] != "P11"
    summary = next(c for c in result["candidates"] if c["plan"] == "P11")
    assert summary["estimated_ms"] == 10000
    assert result["planner_calibration"]["reuse"] == "test-calibration"
