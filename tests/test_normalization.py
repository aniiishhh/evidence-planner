from decimal import Decimal

import pytest

from evidence_planner.datasets import pilot, synthetic
from evidence_planner.models import Observation
from evidence_planner.storage import Store


def test_raw_precision_normalization_and_conflict_records():
    rows, _ = pilot()
    ratio = next(r for r in rows if r.raw_unit == "ratio")
    assert Decimal(ratio.raw_value) * Decimal(ratio.normalization_factor) == Decimal(str(ratio.value))
    assert ratio.unit == "percent"
    assert ratio.raw_unit == "ratio"
    for update in (
        {"normalization_factor": "1"},
        {"raw_unit": "usd"},
        {"printed_decimal_places": 99},
        {"raw_value": "nan"},
        {"conflict": True, "conflict_group": None},
    ):
        with pytest.raises(ValueError):
            Observation.model_validate(dict(ratio.model_dump(), **update))
    generated, entities = synthetic(62, 1000)
    assert len(generated) == 1000
    assert {r.raw_unit for r in generated} >= {"ratio", "percent", "milliseconds", "seconds"}
    assert len(entities["experiment_run"]) == 250
    group = entities["source_conflict"][0]["id"]
    members = [r for r in generated if r.conflict_group == group]
    assert len(members) == 2
    assert len({r.result_identity for r in members}) == 1
    assert members[0].value != members[1].value


def test_store_revalidates_copied_records(tmp_path):
    rows, entities = synthetic(62, 1000)
    # Pydantic model_copy intentionally skips validation: storage must still refuse corruption.
    rows[0] = rows[0].model_copy(update={"normalization_factor": "7"})
    with pytest.raises(ValueError, match="normalization"):
        Store.build(tmp_path / "bad", rows, entities)
