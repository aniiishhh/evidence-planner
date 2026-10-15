import pytest

from evidence_planner.table_linking import parse_wide_table


def test_preserve_configuration_flags_and_percent_support():
    text = """| CoT | UA Hint | Model | SR | SR_AC | SR_UA |
|---|---|---|---|---|---|
| ✓ | ✓ | GPT-4 | 11.70 | 8.63 | 77.78 |
| ✓ | ✗ | GPT-4 | 14.41 | 13.02 | 44.44 |
| - | ✓ | Human | 78.24 | 77.30 | 100.00 |"""
    parsed = parse_wide_table(text, ["The end-to-end task success rate (SR %) on WebArena."])
    assert len(parsed.measurements) == 3
    assert parsed.measurements[0].raw_value == "11.70"
    assert "UA Hint=✓" in parsed.measurements[0].row_label
    assert "UA Hint=✗" in parsed.measurements[1].row_label
    assert parsed.measurements[0].raw_unit == "percent"
    assert parsed.measurements[2].agent_kind == "human"


def test_unknown_unit_not_guessed_from_magnitude_and_subsets_rejected():
    parsed = parse_wide_table("|Method|Success Rate|\n|---|---|\n|A|0.33|", ["Success rates"])
    assert parsed.measurements[0].raw_unit == "unknown"
    with pytest.raises(ValueError, match="overall"):
        parse_wide_table("|Method|Shopping|Gitlab|\n|---|---|---|\n|A|70|60|", ["Benchmark results"])
    with pytest.raises(ValueError, match="configuration"):
        parse_wide_table("|Task Subset|SR|\n|---|---|\n|OCR required|13.4|", ["Success rate"])
