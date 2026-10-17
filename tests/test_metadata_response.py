import pytest

from evidence_planner.metadata_response import parse_metadata_response


def response(text, finish="stop"):
    return {"response": {"choices": [{"finish_reason": finish, "message": {"content": text}}]}}


@pytest.mark.parametrize("text", ['{"axis":"left"}', '```json\n{"axis":"left"}\n```'])
def test_only_json_wrapping_is_normalized(text):
    assert parse_metadata_response(response(text)) == {"axis": "left"}


def test_truncated_response_is_rejected_even_when_prefix_is_valid_json():
    with pytest.raises(ValueError, match="incomplete"):
        parse_metadata_response(response('{"axis":"left"}', "length"))


@pytest.mark.parametrize("text", ['Here is the metadata: {"axis":"left"}', '[{"axis":"left"}]', '```json\n{"axis":"left"}\n```\nAdditional claims'])
def test_extra_prose_and_multiple_record_wrappers_are_not_silently_accepted(text):
    with pytest.raises(ValueError):
        parse_metadata_response(response(text))
