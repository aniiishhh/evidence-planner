import json
import threading
from copy import deepcopy

import pytest
from test_revamp_native import api as api
from test_revamp_native import step

from evidence_planner.revamp import native_ops
from evidence_planner.revamp.compilation_contract import (
    bind_conditions,
    continuation_columns,
    expand_population,
    prune_redundant_steps,
)
from evidence_planner.revamp.grounded_query import (
    Program,
    RowPredicate,
    Selection,
    validate_source_table_context,
    compile_question,
)
from evidence_planner.revamp.row_predicates import apply
from evidence_planner.revamp.scope_selection import multi_paper_hints


def test_condition_exclusion_executes_before_every_physical_route(api):
    q = step(operation="max", limit=1, conditions=[RowPredicate(
        column="c0", field="row", values=["machine 1"], operator="not_in")])
    bind_conditions(q)
    apply(q, api.native)
    results = [native_ops.execute(api, q, route) for route in ("N_SCAN", "N_POST", "N_ORDER")]
    assert all(r["signature"] == results[0]["signature"] for r in results)
    assert results[0]["measurements"][0]["value"] == "2.50"
    assert "r1" not in q.selections[0].rows


def test_prose_conditions_cannot_silently_claim_an_unexecuted_filter():
    with pytest.raises(ValueError, match="executable"):
        bind_conditions(step(conditions=["Exclude the fastest machine"]))


def test_not_in_does_not_treat_unknown_source_fields_as_known_absence(api):
    q = step(row_predicates=[RowPredicate(column="c0", field="field:engine",
                                         values=["Mistral"], operator="not_in")])
    with pytest.raises(ValueError, match="No source rows"):
        apply(q, api.native)


def test_mean_count_normalization_preserves_population_and_missingness(api):
    mean = step(operation="mean", group_by=["field:engine"])
    redundant = step(operation="count", group_by=["field:engine"])
    missing = step(operation="count", count_mode="missing", group_by=["field:engine"])
    subset = step(operation="count", selections=[Selection(column="c0", rows=["r0"])], group_by=["field:engine"])
    program = Program(steps=[mean, redundant, missing, subset], unresolved=[])
    prune_redundant_steps(program, api.native)
    assert program.steps == [mean, missing, subset]


def test_normalization_cannot_erase_a_source_membership_condition(api):
    from evidence_planner.revamp.grounded_query import SourceMembership

    mean = step(operation="mean")
    count = step(operation="count", source_memberships=[SourceMembership(
        target_column="c0", source_column="c0", source_rows=["r0"])])
    program = Program(steps=[mean, count], unresolved=[])
    prune_redundant_steps(program, api.native)
    assert program.steps == [mean, count]


def test_normalization_rejects_unknown_rows_before_they_can_be_pruned(api):
    pair = step(operation="difference", selections=[Selection(column="c0", rows=["r1"]),
                                                    Selection(column="c0", rows=["r0"])])
    invalid = step(selections=[Selection(column="c0", rows=["not-a-row"])])
    with pytest.raises(ValueError, match="source row"):
        prune_redundant_steps(Program(steps=[pair, invalid], unresolved=[]), api.native)


def test_operand_lookup_normalization_does_not_drop_other_rows_or_bounds(api):
    pair = step(operation="difference", selections=[Selection(column="c0", rows=["r1"]),
                                                    Selection(column="c0", rows=["r0"])])
    operand = step(selections=[Selection(column="c0", rows=["r0"])], limit=1)
    other = step(selections=[Selection(column="c0", rows=["r2"])], limit=1)
    bounded = operand.model_copy(update={"lower": "1"})
    program = Program(steps=[pair, operand, other, bounded], unresolved=[])
    prune_redundant_steps(program, api.native)
    assert program.steps == [pair, other, bounded]


def test_only_verified_matching_continuations_expand():
    first = dict(id="c0", paper="p", region="region:a", continuation_of=None,
                 header="Accuracy", metric="success", unit="percent", datatype="number", section="Tasks")
    second = first | dict(id="c1", region="region:b", continuation_of="a")
    unrelated = first | dict(id="c2", region="region:c")
    other_metric = second | dict(id="c3", header="Runtime")
    wire = {"columns": [first, second, unrelated, other_metric]}
    assert continuation_columns(wire) == [["c0", "c1"]]
    q = step(operation="count", population="source_family")
    expand_population(q, wire)
    assert [s.column for s in q.selections] == ["c0", "c1"]
    q.selections[0].rows = ["r0"]
    with pytest.raises(ValueError, match="subset"):
        expand_population(q, wire)


def test_generated_family_schema_cannot_include_a_row_subset(api):
    from evidence_planner.revamp.grounded_query import program_schema

    wire = api.native.wire(["region:z"])
    schema = program_schema(wire, api.native)
    families = [b for b in schema["$defs"]["Step"]["anyOf"]
                if b["properties"]["population"]["enum"] == ["source_family"]]
    assert families
    for branch in families:
        assert not set(branch["properties"]["operation"]["enum"]) & {
            "compare_rows", "difference", "relative_change", "ratio", "percentage_point_change"}
        assert all(s["properties"]["rows"]["maxItems"] == 0
                   for s in branch["properties"]["selections"]["items"]["anyOf"])


def test_hybrid_discovery_does_not_require_an_exhaustive_numeric_catalog(api):
    import json

    class Provider:
        def __init__(self, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            scope = dict(kind="hybrid", answer_contract="explanation", paper_ids=[], regions=[],
                         labels=["passage", "table_row"], purpose="explanation", search_more=True)
            return {"response": {"choices": [{"message": {"content": json.dumps(scope)}}]}}

        def close(self):
            pass

    scope, program, info = compile_question("Find passages and linked measured results.", api.native,
                                           provider_factory=Provider)
    assert scope.kind == "hybrid" and scope.paper_ids == []
    assert program is None and info["method"] == "source_grounded_scope"


def test_separate_results_preserve_reporting_papers_without_adding_benchmark():
    papers = {p: {"short_name": p} for p in ("Alpha", "Beta", "Arena")}
    assert multi_paper_hints("Give separate results: Alpha's cost and Beta's improvement on Arena.",
                             papers, ["Alpha"]) == ["Alpha", "Beta"]


def test_same_complete_rows_and_header_do_not_hide_distinct_table_contexts():
    from types import SimpleNamespace

    row_labels = {"row0": "Task Log (text)", "row1": "Screenshots (vision)",
                  "row2": "Screenshot + Final Response (multimodal)"}
    columns, aliases, facts = {}, {"c0": "g0", "c1": "g1"}, {}
    for i, (region, caption, values) in enumerate((
        ("region:validator", "Table 2: Validator accuracy by website.", [70.0, 56.25, 75.0]),
        ("region:success", "Table 4: Success rate by website.", [70.0, 63.18, 85.71]),
    )):
        record_ids = {}
        for row, value in zip(row_labels, values):
            record = f"measurement:{i}:{row}"
            record_ids[row] = record
            facts[record] = {"data": {"value": {"kind": "printed", "value": str(value)}}}
        columns[f"g{i}"] = {"paper_id": "paper", "region_id": region, "header": "Huggingface",
                             "datatype": "number", "unit": "percent", "rows": record_ids,
                             "caption": caption}
    catalog = SimpleNamespace(columns=columns, aliases=aliases,
        row_aliases={f"r{i}": row for i, row in enumerate(row_labels)}, facts=facts,
        context={"region:validator": [], "region:success": []},
        row_data=lambda row: {"label": row_labels[row]})
    selection = Selection(column="c0", rows=["r0", "r1", "r2"])
    program = SimpleNamespace(steps=[SimpleNamespace(selections=[selection])])
    ambiguous = "In the paper's Huggingface results, what mean is reported for Task Log, Screenshots, and Screenshot + Final Response?"
    with pytest.raises(ValueError, match="multiple tables"):
        validate_source_table_context(program, catalog, ambiguous)

    validate_source_table_context(program, catalog, "What is the mean of the three rows in Table 2?")
    with pytest.raises(ValueError, match="conflicts with the question"):
        validate_source_table_context(program, catalog, "What is the mean success rate for the Task Log, Screenshots, and Screenshot + Final Response rows?")
    correct_table = SimpleNamespace(steps=[SimpleNamespace(selections=[Selection(column="c1", rows=["r0", "r1", "r2"])])])
    validate_source_table_context(correct_table, catalog, "What is the mean success rate for the Task Log, Screenshots, and Screenshot + Final Response rows?")



def test_parallel_translators_share_only_original_input_and_close_clients(api):
    barrier = threading.Barrier(2, timeout=3)
    payloads, closed = [], []
    scope = dict(kind="numerical", paper_ids=["paper"], regions=["region:z"], labels=[], purpose="explanation")
    result = Program(steps=[step(selections=[Selection(column="c0", rows=["r0"])])], unresolved=[]).model_dump()

    class Provider:
        def __init__(self, **kwargs):
            self.identity = id(self)

        def chat(self, messages, **kwargs):
            payload = json.loads(messages[1]["content"])
            if "catalog" not in payload:
                reply = scope
            else:
                payloads.append(deepcopy(payload))
                barrier.wait()
                reply = result
            return {"response": {"choices": [{"message": {"content": json.dumps(reply)}}]}}

        def close(self):
            closed.append(self.identity)

    _, program, info = compile_question("Latency of machine 0?", api.native,
        provider_factory=Provider, parallel_compilation=True)
    assert program is not None and info["audits"][-1]["approved"]
    assert len(payloads) == 2 and payloads[0] == payloads[1]
    assert all("previous" not in p for p in payloads)
    assert len(set(closed)) == 3
