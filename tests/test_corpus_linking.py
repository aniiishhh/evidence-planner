import copy
import hashlib
import json
from collections import Counter

import pytest

from evidence_planner.corpus_linking import (
    dataset_from_reports,
    grounded_claims,
    link_source,
    measurement,
    table_source,
    verify_execution,
)
from evidence_planner.storage import Store


def source_fixture(tmp_path, headers, body, *, caption="Task success rates on WebArena.", roles=None):
    folder = tmp_path / "paper-v1" / "run1"
    folder.mkdir(parents=True)
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"pinned PDF fixture bytes")
    cells = []
    for row, values in enumerate([headers, *body]):
        for col, text in enumerate(values):
            cells.append(
                {
                    "text": text,
                    "start_row_offset_idx": row,
                    "end_row_offset_idx": row + 1,
                    "start_col_offset_idx": col,
                    "end_col_offset_idx": col + 1,
                    "column_header": row == 0,
                    "row_header": col == 0 and row > 0,
                }
            )
    doc = {
        "texts": [{"text": caption}],
        "tables": [
            {
                "captions": [{"$ref": "#/texts/0"}],
                "data": {"num_rows": len(body) + 1, "num_cols": len(headers), "table_cells": cells},
            }
        ],
    }
    (folder / "document.json").write_text(json.dumps(doc))
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"config": {"sha256": digest}, "runid": "run1"}))
    (folder / "regions.json").write_text("[]")
    plan = {
        "orientation": "methods_in_rows",
        "population": "agents",
        "header_rows": 1,
        "columns": [
            {"column": i, "role": role, "metric": metric}
            for i, (role, metric) in enumerate(roles or [("method", "unknown"), ("measurement", "success")])
        ],
        "issues": [],
    }
    source = table_source(folder / "document.json", 0)
    return (
        source,
        plan,
        [{"paper_id": "paper-v1", "sha256": digest, "pdf_path": str(pdf), "title": "Fixture"}],
    )


class FakeProvider:
    def __init__(self, plan):
        self.plan = plan

    def chat(self, messages, **kwargs):
        assert "Never return numerical measurements" in messages[0]["content"]
        request = {"messages": messages, **kwargs}
        return {
            "request": request,
            "response": {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(self.plan)}}]
            },
            "elapsed_ms": 10,
            "replayed": True,
        }


def test_values_are_bound_to_exact_cells_and_units_are_column_local(tmp_path):
    source, plan, _ = source_fixture(
        tmp_path,
        ["Method", "Success rate (%)", "Latency (ms)", "% of total"],
        [["Agent A", "12.30", "1000", "80"], ["Agent B", "12.30 ± 1.20*", "1500", "20"]],
        roles=[
            ("method", "unknown"),
            ("measurement", "success"),
            ("measurement", "latency"),
            ("measurement", "success"),
        ],
    )
    claims, rejected = grounded_claims(source, plan)
    assert len(claims) == 4
    success = [c for c in claims if c["metric_id"] == "success"]
    assert [c["source_cell_index"] for c in success] == [5, 9]
    assert success[1]["raw_value"] == "12.30" and success[1]["uncertainty_raw"] == "1.20"
    assert success[1]["source_marks"] == "*"
    assert [c["value"] for c in claims if c["metric_id"] == "latency"] == [1, 1.5]
    assert Counter(c["reason"] for c in rejected) == {"unanchored_metric_role": 2}
    # A % in another column cannot establish a missing success-rate unit.
    source["table"]["data"]["table_cells"][1]["text"] = "Success rate"
    claims, rejected = grounded_claims(source, plan)
    assert all(c["metric_id"] != "success" for c in claims)
    assert sum(c["reason"] == "unit_not_explicit_or_unsupported" for c in rejected) == 2


def test_ratio_precision_and_duplicate_labels_are_not_repaired_with_reference_values(tmp_path):
    source, plan, _ = source_fixture(
        tmp_path, ["Method", "Success rate (ratio)"], [["A", ".33"], ["B", "0.335"]]
    )
    claims, _ = grounded_claims(source, plan)
    assert [c["value"] for c in claims] == [33, 33.5]
    assert claims[0]["raw_value"] == ".33" and claims[0]["normalization_factor"] == "100"
    # Indistinguishable configurations are quarantined rather than merged.
    source["table"]["data"]["table_cells"][4]["text"] = "A"
    claims, rejected = grounded_claims(source, plan)
    assert claims == [] and len(rejected) == 2
    assert all(r["reason"] == "ambiguous_repeated_configuration_context" for r in rejected)
    assert measurement("17/20") is None and measurement("12 to 14") is None
    assert measurement("33 ± -2") is None


def test_grid_alignment_and_all_column_roles_are_required(tmp_path):
    source, plan, _ = source_fixture(tmp_path, ["Model", "Success rate (%)"], [["5.05", "14.41"]])
    claims, rejected = grounded_claims(source, plan)
    assert not claims and rejected[0]["reason"] == "method_value_disagrees_with_axis_role"
    with pytest.raises(ValueError, match="Every source column"):
        grounded_claims(source, dict(plan, columns=plan["columns"][:1]))
    source["table"]["data"]["table_cells"][2]["text"] = "Agent A"
    source["table"]["data"]["table_cells"].append(copy.deepcopy(source["table"]["data"]["table_cells"][3]))
    claims, rejected = grounded_claims(source, plan)
    assert not claims and all(c["reason"] == "ambiguous_measurement_span" for c in rejected)


def test_semantic_identities_share_configs_and_separate_contexts_and_metrics(tmp_path):
    source, plan, papers = source_fixture(
        tmp_path,
        ["Method", "Dataset", "Success rate (%)", "Latency (s)"],
        [["A", "WebArena", "12.3", "2"], ["B", "WebArena", "20.0", "3"], ["A", "WebVoyager", "50.0", "1"]],
        roles=[
            ("method", "unknown"),
            ("context", "unknown"),
            ("measurement", "success"),
            ("measurement", "latency"),
        ],
    )
    report = link_source(source, FakeProvider(plan))
    rows, entities = dataset_from_reports([report], papers)
    assert len(rows) == 6 and len(entities["method_configuration"]) == 2
    assert len(entities["reporting_group"]) == 4  # two source contexts x two measured columns
    assert rows[0].configuration_id == rows[1].configuration_id == rows[4].configuration_id
    assert rows[0].reporting_group == rows[2].reporting_group
    assert rows[0].reporting_group != rows[4].reporting_group
    assert rows[0].benchmark_id == "WebArena" and rows[4].benchmark_id == "WebVoyager"
    Store.build(tmp_path / "rocks", rows, entities)
    with Store(tmp_path / "rocks") as store:
        assert verify_execution(store, rows) == 4 * 2 * (8 + 15)
    altered = copy.deepcopy(report)
    altered["claims"][0]["raw_value"] = "99"
    with pytest.raises(ValueError, match="do not reproduce"):
        dataset_from_reports([altered], papers)
    document = source["source_document"]
    raw = json.loads(open(document).read())
    raw["tables"][0]["data"]["table_cells"][6]["text"] = "13.3"
    with open(document, "w") as f:
        json.dump(raw, f)
    with pytest.raises(ValueError, match="changed after linking"):
        dataset_from_reports([report], papers)


def test_empty_machine_population_preserves_aggregate_contract(tmp_path):
    source, plan, papers = source_fixture(tmp_path, ["Method", "Success rate (%)"], [["Human", "80.0"]])
    report = link_source(source, FakeProvider(plan))
    rows, entities = dataset_from_reports([report], papers)
    Store.build(tmp_path / "rocks", rows, entities)
    with Store(tmp_path / "rocks") as store:
        assert verify_execution(store, rows) == 3 * 23


def test_publication_waits_for_reference_verification(tmp_path):
    from evidence_planner.corpus_linking import publish_dataset

    source, plan, papers = source_fixture(tmp_path, ["Method", "Success rate (%)"], [["Agent A", "10.0"]])
    rows, entities = dataset_from_reports([link_source(source, FakeProvider(plan))], papers)
    target = tmp_path / "publication"

    def fail(store, rows):
        raise RuntimeError("deliberate oracle disagreement")

    with pytest.raises(RuntimeError, match="oracle disagreement"):
        publish_dataset(target, rows, entities, verifier=fail)
    assert not target.exists()
    assert not list(tmp_path.glob(".publication.building-*"))
    assert publish_dataset(target, rows, entities) == 46
    assert target.exists()


def test_model_cannot_discard_body_rows_by_extending_the_header(tmp_path):
    source, plan, _ = source_fixture(
        tmp_path, ["Method", "Success rate (%)"], [["Agent A", "10.0"], ["Agent B", "20.0"]]
    )
    claims, rejected = grounded_claims(source, dict(plan, header_rows=2))
    assert claims == [] and rejected[0]["reason"] == "header_depth_disagrees_with_source"


def test_transposed_methods_share_task_scope_and_keep_original_cells(tmp_path):
    source, plan, papers = source_fixture(
        tmp_path,
        ["Task", "CC-Net", "Human"],
        [["book-flight", "0.33", "1.00"], ["click-button", "50.0", "100.0"]],
        caption="Mean scores of our agent and human participants on MiniWoB++.",
        roles=[("context", "unknown"), ("measurement", "score"), ("measurement", "score")],
    )
    plan["orientation"] = "transposed"
    report = link_source(source, FakeProvider(plan))
    assert [c["source_cell_index"] for c in report["claims"]] == [4, 5, 7, 8]
    rows, entities = dataset_from_reports([report], papers)
    assert len(rows) == 4 and len(entities["reporting_group"]) == 2
    assert rows[0].reporting_group == rows[1].reporting_group
    assert rows[0].configuration_id == rows[2].configuration_id
    assert [r.value for r in rows] == [0.33, 1, 50, 100]  # No guessed ratio-to-percent conversion.
    assert {r.unit for r in rows} == {"source_score"}
    assert rows[1].agent_kind == "human"
    assert {r.benchmark_id for r in rows} == {"MiniWoB++"}
    Store.build(tmp_path / "rocks", rows, entities)
    with Store(tmp_path / "rocks") as store:
        assert verify_execution(store, rows) == 2 * 3 * 23


def test_transposed_mixed_metrics_and_ambiguous_units_are_refused(tmp_path):
    source, plan, _ = source_fixture(
        tmp_path,
        ["Task", "Agent A", "Agent B"],
        [["Shopping", "10%", "20%"]],
        caption="Mean scores on WebArena.",
        roles=[("context", "unknown"), ("measurement", "score"), ("measurement", "score")],
    )
    plan["orientation"] = "transposed"
    claims, rejected = grounded_claims(source, plan)
    assert claims == [] and all(r["reason"] == "unit_not_explicit_or_unsupported" for r in rejected)
    plan["columns"][2]["metric"] = "latency"
    claims, rejected = grounded_claims(source, plan)
    assert claims == [] and rejected[0]["reason"] == "mixed_transposed_measurement_metrics"
