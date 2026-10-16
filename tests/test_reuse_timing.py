"""Catch accidental inclusion of independent verification in production latency."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from evidence_planner.models import Query


def test_selected_latency_excludes_slow_independent_reference_and_checker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    benchmark = importlib.import_module("evaluate_reuse")
    clock = [0.0]

    def reference_answer(query):
        clock[0] += 0.1
        return []

    def verify(*args):
        clock[0] += 0.2

    def hydrate(*args):
        clock[0] += 0.002
        return 2.0, 0

    def run(*args, **kwargs):
        clock[0] += 0.001
        return {"execution": {"ids": []}, "explain": {"selected": "P04", "planning_ms": 0.1}}

    monkeypatch.setattr(benchmark, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(benchmark, "available", lambda *args: False)
    monkeypatch.setattr(benchmark, "check_execution", verify)
    monkeypatch.setattr(benchmark, "hydrate", hydrate)
    monkeypatch.setattr(benchmark, "checked", lambda *args: ({"work": {}}, 1.0, 2.0))
    query = Query(comparison_scope="mock-0", metric_id="success", filters={})
    row = benchmark.measure(
        object(),
        {"query": query.model_dump(), "id": "abc"},
        "cold",
        SimpleNamespace(answer=reference_answer),
        {
            "candidates": ["P01", "P02", "P03", "P04", "P11", "P12"],
            "order_seed": 17,
            "warmups": 0,
            "repetitions": 2,
        },
        SimpleNamespace(run=run),
    )
    assert row["total_raw_ms"] == pytest.approx([3.0, 3.0])
