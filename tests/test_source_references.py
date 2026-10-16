import copy
import json
from pathlib import Path

import pytest

from evidence_planner.source_references import number, validate_annotations

ROOT = Path(__file__).resolve().parents[1] / "data/qa/source-qa-v1"


def bundle():
    return [
        json.loads((ROOT / p).read_text())
        for p in ("scoring/table-references.json", "scoring/chart-references.json", "audit-regions.json")
    ]


def test_reference_counts_preserve_categorical_table_and_selected_chart_coverage():
    counts = validate_annotations(*bundle())
    assert counts == dict(
        frozen_tables=20,
        auxiliary_tables=1,
        numeric_tables=20,
        categorical_tables=1,
        numerical_values=210,
        categorical_cells=40,
        chart_regions=12,
        simple_charts=11,
        chart_values=28,
    )


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", True, None, "not a number"])
def test_nonfinite_or_nonnumeric_references_refuse(value):
    with pytest.raises(ValueError):
        number(value)


def test_corrupted_annotations_fail_before_scoring():
    tables, charts, audit = bundle()
    mutations = [
        lambda t, c: t["tables"].pop(0),
        lambda t, c: t["tables"].append(copy.deepcopy(t["tables"][0])),
        lambda t, c: t["tables"][-2]["rows"][0]["printed_values"].__setitem__(0, "1"),
        lambda t, c: c["charts"][0]["points"][0].__setitem__("absolute_tolerance", "0"),
        lambda t, c: c["charts"][1]["derived"][0].__setitem__("value", "9.9"),
        lambda t, c: c["charts"][0]["source_crops"][0].__setitem__("page", 999),
        lambda t, c: c["charts"][7].__setitem__("simple_numeric_audit", True),
    ]
    for mutate in mutations:
        t, c = copy.deepcopy(tables), copy.deepcopy(charts)
        mutate(t, c)
        with pytest.raises(ValueError):
            validate_annotations(t, c, audit)
