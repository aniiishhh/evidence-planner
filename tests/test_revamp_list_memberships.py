from types import SimpleNamespace

import pytest

from evidence_planner.revamp import list_memberships as lm
from evidence_planner.revamp.source_context import checked_span


@pytest.fixture
def catalog():
    labels = {"r1": "Task-One", "r2": "email-inbox", "r3": "task-missing-plural"}
    cell = {"id": "cell:list", "kind": "cell", "paper_id": "paper",
            "data": {"source": {"text": "Task-One, email- inbox, task-missing"}}}
    return SimpleNamespace(
        aliases={"t": "target", "s": "source"},
        row_alias={"r1": "a1", "r2": "a2", "r3": "a3", "rs": "as"},
        row_aliases={"a1": "r1", "a2": "r2", "a3": "r3", "as": "rs"},
        columns={"target": {"datatype": "number", "rows": dict.fromkeys(labels), "paper_id": "paper", "region_id": "results"},
                 "source": {"datatype": "text", "rows": {"rs": "cell:list"}, "paper_id": "paper", "region_id": "lists"}},
        cells={cell["id"]: cell}, row_data=lambda row: {"label": labels[row]},
    )


def test_source_list_keys_are_exact_and_line_wrapping_does_not_invent_identity():
    assert lm.tokens("Task-One, email- inbox") == ["task-one", "email-inbox"]
    assert lm.tokens("This is a prose sentence, not a list of identifiers.") == []
    assert lm.key("task-missing") != lm.key("task-missing-plural")


def test_literal_membership_intersects_rows_and_exposes_unmatched_source_keys(catalog):
    relations = lm.offerings(catalog, [{"id": "s"}, {"id": "t"}])
    step = SimpleNamespace(source_memberships=[SimpleNamespace(target_column="t", source_column="s", source_rows=["as"])],
                           selections=[SimpleNamespace(column="t", rows=[])])
    coverage, supports = lm.apply(step, catalog, relations)
    assert step.selections[0].rows == ["a1", "a2"]
    assert coverage[0]["unmatched_keys"] == ["task-missing"]
    assert checked_span(catalog.cells["cell:list"], supports[0]) == "Task-One, email- inbox, task-missing"
    step.selections[0].rows = ["a1"]
    lm.apply(step, catalog, relations)
    assert step.selections[0].rows == ["a1"]
    step.selections[0].rows = ["a3"]
    with pytest.raises(ValueError, match="No exact"):
        lm.apply(step, catalog, relations)


def test_foreign_papers_and_ambiguous_target_keys_offer_no_relation(catalog):
    columns = [{"id": "s"}, {"id": "t"}]
    catalog.columns["source"]["paper_id"] = "another"
    assert lm.offerings(catalog, columns) == []
    catalog.columns["source"]["paper_id"] = "paper"
    catalog.row_data = lambda row: {"label": "same-name"}
    assert lm.offerings(catalog, columns) == []


def test_membership_requires_an_offered_relation_and_unique_source_rows(catalog):
    relations = lm.offerings(catalog, [{"id": "s"}, {"id": "t"}])
    membership = SimpleNamespace(target_column="t", source_column="s", source_rows=["as", "as"])
    step = SimpleNamespace(source_memberships=[membership], selections=[SimpleNamespace(column="t", rows=[])])
    with pytest.raises(ValueError, match="Duplicate"):
        lm.apply(step, catalog, relations)
    membership.source_rows = ["unknown"]
    with pytest.raises(ValueError, match="offered"):
        lm.apply(step, catalog, relations)
