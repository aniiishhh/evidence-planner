"""Design-contract boundaries; these do not claim ingestion or query accuracy."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from evidence_planner.revamp.contracts import EvidenceBundle, QuerySpec, Value

BASE = Path("data/revamp/contracts-v1/fixtures")


def example():
    return json.loads((BASE / "2401.13919v4.json").read_text())


@pytest.mark.parametrize("path", sorted(BASE.glob("*.json")))
def test_source_design_examples_round_trip_without_losing_tokens(path):
    original = json.loads(path.read_text())
    model = EvidenceBundle.model_validate(original)
    assert EvidenceBundle.model_validate_json(model.model_dump_json()).model_dump(mode="json") == original


@pytest.mark.parametrize("bad", [float("nan"), 57.1, "NaN", "Infinity", "1_000"])
def test_numeric_domain_rejects_floats_and_nonfinite_or_noncanonical_strings(bad):
    with pytest.raises(ValidationError):
        Value(kind="printed", raw_token="57.1", raw_decimal=bad, unit="percent")


def test_printed_precision_and_explicit_conversion_are_preserved():
    value = Value(kind="printed", raw_token=".3300", raw_decimal=".3300", unit="ratio", normalized_decimal="33.00", normalized_unit="percent", factor="100")
    assert value.raw_decimal == ".3300" and value.normalized_decimal == "33.00"
    with pytest.raises(ValidationError, match="Normalized"):
        Value.model_validate({**value.model_dump(), "normalized_decimal": "33.01"})


def test_missing_is_not_zero_and_estimates_need_declared_tolerance():
    missing = Value(kind="missing", raw_token="-", raw_decimal=None, unit="percent", missing_reason="not_reported")
    assert missing.raw_decimal is None
    with pytest.raises(ValidationError, match="invented"):
        Value.model_validate({**missing.model_dump(), "raw_decimal": "0"})
    with pytest.raises(ValidationError, match="tolerance"):
        Value(kind="visual_estimate", raw_token=None, raw_decimal=".55", unit=None)
    assert Value(kind="visual_estimate", raw_token=None, raw_decimal=".55", unit=None, estimate_error=".02").estimate_error == ".02"


def test_dangling_and_cross_paper_source_links_are_rejected():
    data = example()
    data["measurements"][0]["owner_id"] = "not-a-cell"
    with pytest.raises(ValidationError, match="Dangling"):
        EvidenceBundle.model_validate(data)
    data = example()
    second = deepcopy(data["papers"][0])
    second["id"] = "another-paper"
    data["papers"].append(second)
    data["anchors"][0]["paper_id"] = second["id"]
    with pytest.raises(ValidationError, match="ownership"):
        EvidenceBundle.model_validate(data)


def test_unresolved_merged_cell_cannot_be_promoted_to_a_measurement():
    data = example()
    data["cells"][0]["interpretation"] = "multiple_values"
    with pytest.raises(ValidationError, match="Unresolved"):
        EvidenceBundle.model_validate(data)


def test_dual_axis_series_cannot_point_to_the_other_metric_axis():
    data = json.loads((BASE / "2602.14296v1.json").read_text())
    wrong = next(a["id"] for a in data["axes"] if a["side"] == "right")
    data["series"][0]["y_axis_id"] = wrong
    with pytest.raises(ValidationError, match="axis/panel/metric"):
        EvidenceBundle.model_validate(data)


def test_numeric_chart_coordinate_cannot_use_an_unrelated_unit():
    data = json.loads((BASE / "2602.14296v1.json").read_text())
    series = data["series"][0]
    data["points"] = [{"id": "point", "paper_id": series["paper_id"], "anchor_ids": series["anchor_ids"], "provenance_id": series["provenance_id"], "series_id": series["id"], "x": {"kind": "printed", "raw_token": "200", "raw_decimal": "200", "unit": "milliseconds"}}]
    with pytest.raises(ValidationError, match="coordinate unit"):
        EvidenceBundle.model_validate(data)


def test_continued_table_cannot_reference_itself():
    data = example()
    data["tables"][0]["continuation_of"] = data["tables"][0]["id"]
    with pytest.raises(ValidationError, match="Cyclic table"):
        EvidenceBundle.model_validate(data)


def test_unknown_controls_cannot_become_a_verified_comparison():
    data = example()
    data["comparison_scopes"] = [{"id": "comparison", "context_ids": [data["contexts"][0]["id"]], "required_conditions": ["task_set"], "fixed_conditions": {"task_set": "known"}, "varying_conditions": [], "state": "verified", "supporting_anchor_ids": [data["anchors"][0]["id"]]}]
    with pytest.raises(ValidationError, match="Unknown or incompatible"):
        EvidenceBundle.model_validate(data)


def test_coverage_and_duplicate_ids_are_not_silently_accepted():
    data = example()
    data["coverage"][0].update(status="complete_annotated_targets", represented_targets=1, annotated_targets=2)
    with pytest.raises(ValidationError, match="matching denominator"):
        EvidenceBundle.model_validate(data)
    data = example()
    data["cells"].append(deepcopy(data["cells"][0]))
    with pytest.raises(ValidationError, match="Duplicate"):
        EvidenceBundle.model_validate(data)


def test_source_completeness_requires_a_bound_audit():
    data = example()
    data["coverage"][0]["source_completeness"] = "audited"
    with pytest.raises(ValidationError, match="audit binding"):
        EvidenceBundle.model_validate(data)


def test_semantic_assertion_requires_a_real_subject():
    data = example()
    data["assertions"] = [{"id": "assertion", "paper_id": data["papers"][0]["id"], "anchor_ids": [data["anchors"][0]["id"]], "provenance_id": data["provenance"][0]["id"], "subject_kind": "configuration", "subject_id": "unlinked-configuration", "predicate": "uses_reusable_tools", "truth": "true"}]
    with pytest.raises(ValidationError, match="Dangling configurations"):
        EvidenceBundle.model_validate(data)


def test_exhaustive_maximum_cannot_use_a_semantic_shortlist():
    query = dict(operation="aggregate", paper_ids=["2401.13919v4"], scope_description="Full automatic evaluator matrix", population="resolved_source_scope", metric="success_rate", unit="percent", aggregate="max", exhaustiveness="all_eligible_stored")
    assert QuerySpec(**query).aggregate == "max"
    with pytest.raises(ValidationError, match="shortlist"):
        QuerySpec(**{**query, "population": "semantic_shortlist"})


def test_arithmetic_requires_ordered_operands_and_grouping_is_not_ignored():
    query = dict(operation="arithmetic", paper_ids=["2401.13919v4"], scope_description="Same backbone across evaluators", population="resolved_source_scope", metric="success_rate", unit="percent", arithmetic="percentage_points", operands=["left", "right"], exhaustiveness="all_eligible_stored")
    assert QuerySpec(**query).operands == ["left", "right"]
    with pytest.raises(ValidationError, match="two explicit"):
        QuerySpec(**{**query, "operands": ["left"]})
    with pytest.raises(ValidationError, match="ignore grouping"):
        QuerySpec(**{**query, "group_by": ["backbone"]})
