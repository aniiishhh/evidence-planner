import sqlite3
from copy import deepcopy
from decimal import Decimal
from types import SimpleNamespace

import pytest

from evidence_planner.revamp import native_ops
from evidence_planner.revamp.grounded_query import Program, Selection, Step, validate_program
from evidence_planner.revamp.native_catalog import NativeCatalog, effective_unit, literal_unit, template_text
from evidence_planner.revamp.native_index import NativeIndex


class Store:
    def __init__(self, records):
        self.entries = {r["id"]: r for r in records}
        self.stats = {"kinds": {"measurement": 3, "cell": 3}}

    def records(self, kind):
        return [r for r in self.entries.values() if r["kind"] == kind]

    def get(self, key):
        return self.entries[key]

    def posting(self, field, value):
        if field == "parent":
            return [r["id"] for r in self.entries.values() if value in r.get("parent_ids", [])]
        return [r["id"] for r in self.records(value)]


@pytest.fixture
def api(tmp_path):
    records = [
        {"id": "region:z", "kind": "region", "data": {"original_caption": "Task latency"}, "parent_ids": []}
    ]
    for i, value in enumerate(["2.50", "10.00", None]):
        rid = f"row:z:{i}"
        cell = f"cell:z:{i}"
        facts = {
            "block": 0,
            "column": 1,
            "row_label": {"text": f"machine {i}"},
            "header": {"text": "Latency (ms)"},
            "group": {"text": "Tasks"},
            "metric": "latency",
            "unit_issue": None,
            "value": {
                "kind": "missing" if value is None else "printed",
                "raw_decimal": value,
                "raw_token": value or "n/a",
                "unit": None,
            },
        }
        records.extend(
            [
                {
                    "id": rid,
                    "kind": "row",
                    "parent_ids": ["region:z"],
                    "data": {"label": f"machine {i}", "group": {"text": "Tasks"}},
                },
                {
                    "id": rid.replace("row:", "configuration:"),
                    "kind": "configuration",
                    "parent_ids": ["region:z"],
                    "data": {"fields": [{"header": "engine", "value": "Mistral" if i < 2 else "Unknown"}]},
                },
                {
                    "id": cell,
                    "kind": "cell",
                    "parent_ids": ["region:z", rid],
                    "paper_id": "paper",
                    "data": facts,
                },
                {
                    "id": f"measurement:z:{i}",
                    "kind": "measurement",
                    "parent_ids": ["region:z", rid],
                    "paper_id": "paper",
                    "data": {
                        "source_fact": facts,
                        "region_id": "region:z",
                        "row_id": rid,
                        "value": facts["value"],
                    },
                },
            ]
        )
    store = Store(records)
    cat = NativeCatalog(store, {"paper": {"short_name": "Renamed source"}})
    index = NativeIndex(tmp_path, cat, "synthetic")
    instance = SimpleNamespace(
        store=store,
        native=cat,
        native_index=index,
        source=lambda r, rd: {"paper": "Renamed source", "region_id": "region:z"},
        measurement=lambda r, rd: {
            "id": r["id"],
            "value": r["data"]["value"]["raw_decimal"],
            "raw_token": r["data"]["value"]["raw_token"],
            "row": r["data"]["source_fact"]["row_label"]["text"],
            "column": "Latency (ms)",
            "source": {"region_id": "region:z"},
        },
        _bounded=lambda q, v: not q.lower or Decimal(v) > Decimal(q.lower),
    )
    yield instance
    index.close()


def step(**changes):
    return Step(
        **(
            dict(
                label="native test",
                operation="lookup",
                selections=[Selection(column="c0", rows=[])],
                direction="higher",
                limit=5,
                lower="",
                upper="",
                lower_inclusive=True,
                upper_inclusive=True,
                count_mode="numeric",
                group_by=[],
                distinct_field="value",
                conditions=[],
            )
            | changes
        )
    )


def test_three_actual_routes_agree_and_use_indexes(api):
    results = [native_ops.execute(api, step(), p) for p in ("N_SCAN", "N_POST", "N_ORDER")]
    assert all(r["signature"] == results[0]["signature"] for r in results)
    assert results[0]["work"]["entity_fetches"] >= 3
    assert results[1]["work"]["posting_entries"] == 3
    assert results[2]["work"]["ordered_entries"] == 2
    assert all(m["unit"] == "milliseconds" for m in results[0]["measurements"])


def test_exact_mean_grouped_with_config_join(api):
    q = step(operation="mean", group_by=["field:engine"])
    result = native_ops.execute(api, q, "N_POST")
    group = result["analytical"]["groups"][0]
    assert group["value"] == "6.25"
    assert group["contributing_count"] == 2
    assert group["keys"] == ["Mistral"]


def test_missing_not_zero_and_empty_not_sum(api):
    q = step(operation="count", count_mode="missing")
    assert native_ops.execute(api, q, "N_POST")["analytical"]["groups"][0]["value"] == "1"
    q = step(operation="sum", selections=[Selection(column="c0", rows=["r2"])])
    with pytest.raises(ValueError, match="No stored rows"):
        native_ops.execute(api, q, "N_POST")


def test_zero_count_has_examined_population_and_no_fabricated_group(api):
    q = step(operation="count", count_mode="missing", selections=[Selection(column="c0", rows=["r0", "r1"])])
    result = native_ops.execute(api, q, "N_POST")
    group = result["analytical"]["groups"][0]
    assert group["value"] == "0"
    assert group["member_ids"] == []
    assert group["population"]["examined_record_count"] == 2
    assert group["source"]["region_id"] == "region:z"
    grouped = native_ops.execute(api, q.model_copy(update={"group_by": ["field:engine"]}), "N_POST")
    assert grouped["analytical"]["groups"] == []


def test_zero_threshold_count_has_same_population_across_routes(api):
    q = step(operation="count", lower="100")
    results = [native_ops.execute(api, q, plan) for plan in ("N_SCAN", "N_POST", "N_ORDER")]
    assert all(r["signature"] == results[0]["signature"] for r in results)
    assert results[0]["analytical"]["population"]["examined_record_count"] == 2


def test_identity_label_does_not_imply_metric_unit():
    fact = {"header": {"text": "Success"}, "row_label": {"text": "count-shapes", "word_ids": ["w1"]},
            "fields": [{"role": "label", "header": "Task"}],
            "value": {"raw_token": "5", "unit": "count"},
            "unit_evidence": {"source": {"word_ids": ["w1"]}}}
    assert effective_unit(fact) == (None, "unresolved_unit")


def test_explicit_backbone_field_needs_no_known_model_brand(api):
    for i, config in enumerate(api.native.configs.values()):
        config["data"]["fields"].append({"header": "Backbone", "value": "Cedar" if i < 2 else "Willow"})
    program = Program(steps=[step(operation="mean", group_by=["backbone"])], unresolved=[])
    validate_program(program, api.native, ["region:z"], "mean latency by backbone")
    assert program.steps[0].group_by == ["field:Backbone"]
    group = native_ops.execute(api, program.steps[0], "N_POST")["analytical"]["groups"][0]
    assert group["keys"] == ["Cedar"]


def comparison_columns(api, tmp_path):
    additions = []
    for record in list(api.store.entries.values()):
        if record["kind"] not in {"cell", "measurement"}:
            continue
        new = deepcopy(record)
        index = int(new["id"].rsplit(":", 1)[1])
        new["id"] = new["id"].replace(":z:", ":other:")
        fact = new["data"]["source_fact"] if new["kind"] == "measurement" else new["data"]
        fact["column"] = 2
        fact["header"]["text"] = "Alternative latency (ms)"
        fact["value"]["raw_decimal"] = ["3.5", "10", None][index]
        fact["value"]["raw_token"] = ["3.5", "10", "n/a"][index]
        additions.append(new)
    api.store.entries.update({r["id"]: r for r in additions})
    api.store.stats["kinds"].update(measurement=6, cell=6)
    api.native = NativeCatalog(api.store, api.native.papers)
    api.native_index.close()
    api.native_index = NativeIndex(tmp_path / "comparison", api.native, "comparison")
    by_header = {g["header"]: api.native.column_alias[gid] for gid, g in api.native.columns.items()}
    return [Selection(column=by_header[h], rows=[]) for h in ("Latency (ms)", "Alternative latency (ms)")]


@pytest.mark.parametrize("predicate,sql", [("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">="), ("eq", "="), ("ne", "<>")])
def test_source_row_comparison_matches_sqlite(api, tmp_path, predicate, sql):
    q = step(operation="compare", comparison=predicate, count_mode="all", selections=comparison_columns(api, tmp_path))
    validate_program(Program(steps=[q], unresolved=[]), api.native, ["region:z"], "compare latencies")
    db = sqlite3.connect(":memory:")
    db.execute("create table truth (row_label text, a numeric, b numeric)")
    db.executemany("insert into truth values (?,?,?)", [("machine 0", "2.5", "3.5"), ("machine 1", "10", "10"), ("machine 2", None, None)])
    expected = [r[0] for r in db.execute(f"select row_label from truth where a {sql} b order by row_label")]
    results = [native_ops.execute(api, q, p) for p in ("N_SCAN", "N_POST")]
    assert results[0]["signature"] == results[1]["signature"]
    group = results[0]["analytical"]["groups"][0]
    assert [r["row"] for r in group["comparison_rows"]] == expected
    assert int(group["value"]) == len(expected)
    assert group["unknown_count"] == 1
    assert group["population"]["examined_row_count"] == 3
    assert results[0]["work"]["decimal_comparisons"] == 2
    db.close()


def test_comparison_refuses_incompatible_units_and_preserves_zero_provenance(api, tmp_path):
    q = step(operation="compare", comparison="lt", count_mode="all", selections=comparison_columns(api, tmp_path))
    for r in api.native.facts.values():
        if r["data"]["source_fact"]["column"] == 2:
            r["data"]["source_fact"]["header"]["text"] = "Cost (USD)"
    result = native_ops.execute(api, q, "N_POST")
    group = result["analytical"]["groups"][0]
    assert group["value"] == "0"
    assert group["unknown_count"] == 3
    assert group["contributing_count"] == 0
    assert group["source"]["region_id"] == "region:z"
    from evidence_planner.revamp.synthesis import render_numerical
    answer = render_numerical(result)
    assert "3 rows could not be compared" in answer["sentences"][0]["text"]


def test_comparison_requires_explicit_contract_and_no_ordered_missing_scan(api, tmp_path):
    from evidence_planner.revamp.grounded_runtime import EvidenceAPI
    selections = comparison_columns(api, tmp_path)
    q = step(operation="compare", comparison="lt", count_mode="all", selections=selections)
    assert Step.model_validate(q.model_dump() | {"operation": "compare_rows"}).operation == "compare"
    api.cost_model = None
    assert not next(p for p in EvidenceAPI.plans(api, q) if p["id"] == "N_ORDER")["eligible"]
    for invalid in (q.model_copy(update={"comparison": None}), q.model_copy(update={"count_mode": "numeric"}),
                    q.model_copy(update={"selections": [selections[0], selections[0]]})):
        with pytest.raises(ValueError):
            validate_program(Program(steps=[invalid], unresolved=[]), api.native, ["region:z"], "compare latencies")


def test_cost_run_refuses_activation_when_binding_changes(api, tmp_path, monkeypatch):
    from evidence_planner.revamp import native_costs
    from evidence_planner.revamp.grounded_runtime import EvidenceAPI
    api.root = tmp_path
    api.descriptor = {"generation_id": "fixture"}
    api.plans = lambda q: EvidenceAPI.plans(api, q)
    api.execute = lambda q, p, v: native_ops.execute(api, q, p)
    bindings = iter(["start", "start", "changed"])
    monkeypatch.setattr(native_costs, "identity", lambda _: next(bindings))
    monkeypatch.setattr(native_costs, "workload", lambda _: [("calibration", step(), None), ("validation", step(operation="max"), None)])
    with pytest.raises(RuntimeError, match="changed during measurement"):
        native_costs.calibrate(api, repetitions=1)
    directory = tmp_path / "artifacts/revamp/native-cost-models"
    assert (directory / "start-measurements.json").exists()
    assert not (directory / "start.json").exists()
    assert api.cost_model is None


def test_paired_exact_operands_and_units(api):
    q = step(
        operation="difference",
        selections=[Selection(column="c0", rows=["r1"]), Selection(column="c0", rows=["r0"])],
    )
    assert native_ops.execute(api, q, "N_ORDER")["analytical"]["groups"][0]["value"] == "7.5"
    for f in api.native.facts.values():
        f["data"]["source_fact"]["header"]["text"] = "Unspecified metric"
    with pytest.raises(ValueError, match="established"):
        native_ops.execute(api, q, "N_POST")


def test_no_unknown_rows_columns_fields_or_question_bounds(api):
    for q in (
        step(selections=[Selection(column="c999", rows=[])]),
        step(selections=[Selection(column="c0", rows=["r999"])]),
        step(group_by=["field:imaginary"]),
        step(lower="19"),
    ):
        with pytest.raises(ValueError):
            validate_program(Program(steps=[q], unresolved=[]), api.native, ["region:z"], "values above 4")


def test_unit_conflict_and_templates():
    assert literal_unit("Latency (ms)") == "milliseconds"
    assert literal_unit("TCT (seconds)") == "seconds"
    fact = {
        "header": {"text": "Time (ms)"},
        "row_label": {"text": "Rate (%)"},
        "value": {"raw_token": "5", "unit": None},
    }
    assert effective_unit(fact) == (None, "conflicting_literal_units")
    assert template_text("Paper\nSection: C System prompts\nYou are an agent")
    assert not template_text("Paper\nSection: 3 Trajectory-as-exemplar prompting\nMethod explanation")


def test_bounded_compiler_repair_and_independent_audit(api):
    import json

    from evidence_planner.revamp.grounded_query import compile_question

    scope = dict(
        kind="numerical",
        paper_ids=["paper"],
        regions=["region:z"],
        labels=[],
        purpose="explanation",
    )
    invalid = Program(steps=[step(group_by=["field:invented"])], unresolved=[]).model_dump()
    correct = Program(
        steps=[step(selections=[Selection(column="c0", rows=["r1"])])], unresolved=[]
    ).model_dump()
    replies = [scope, invalid, correct, correct]
    payloads = []

    class Provider:
        def __init__(self, **kw):
            pass

        def chat(self, messages, **kw):
            payloads.append(json.loads(messages[1]["content"]))
            return {"response": {"choices": [{"message": {"content": json.dumps(replies.pop(0))}}]}}

        def close(self):
            pass

    _, program, info = compile_question(
        "What latency is listed for machine 1?", api.native, provider_factory=Provider
    )
    assert program.steps[0].selections[0].rows == ["r1"]
    assert len(info["audits"]) == 2
    assert not info["audits"][0]["approved"]
    assert len(payloads) == 4  # Scope, compile, one repair, independent compile.
    assert "previous" not in payloads[-1] and "program" not in payloads[-1]
    assert "2.50" not in json.dumps(payloads)


def test_scope_shortlist_has_one_expansion_and_does_not_certify_global_aggregates(api):
    import json

    from evidence_planner.revamp.grounded_query import compile_question

    class Index:
        regions = {"region:z": {"paper": "paper"}}
        def retrieve(self, question, hinted, *, round_number, coverage_papers=(), previous_regions=()):
            return {"papers": api.native.papers, "source_regions": {"region:z": {"paper": "paper"}},
                    "source_attributes": []}, {"candidate_catalog_complete": False, "round": round_number + 1}

    api.native.scope_catalog_index = Index()

    class Provider:
        calls = 0
        def __init__(self, **kwargs): pass
        def close(self): pass
        def chat(self, *args, **kwargs):
            self.calls += 1
            scope = {"kind": "semantic", "paper_ids": [], "regions": [], "labels": ["passage"],
                     "purpose": "explanation", "search_more": self.calls == 1}
            return {"response": {"choices": [{"message": {"content": json.dumps(scope)}}]}}

    _, _, info = compile_question("Find a method", api.native, provider_factory=Provider)
    assert len(info["catalog_retrieval"]) == 2

    class Exhaustive(Provider):
        def chat(self, *args, **kwargs):
            self.calls += 1
            scope = {"kind": "numerical", "paper_ids": [], "regions": ["region:z"], "labels": [],
                     "purpose": "explanation", "population_scope": "whole_corpus"}
            return {"response": {"choices": [{"message": {"content": json.dumps(scope)}}]}}

    with pytest.raises(ValueError, match="cannot establish"):
        compile_question("Maximum across the whole database", api.native, provider_factory=Exhaustive)

    class Discovery(Provider):
        def chat(self, *args, **kwargs):
            self.calls += 1
            scope = {"kind": "semantic", "paper_ids": [], "regions": [], "labels": ["passage"],
                     "purpose": "explanation", "search_more": True}
            return {"response": {"choices": [{"message": {"content": json.dumps(scope)}}]}}

    _, _, info = compile_question("Find relevant studies", api.native, provider_factory=Discovery)
    assert len(info["catalog_retrieval"]) == 2
    assert info["catalog_retrieval"][-1]["scope_search_limited"]
    assert info["catalog_retrieval"][-1]["semantic_coverage"] == "retrieved_subset"


def test_typed_intent_signature_preserves_population_and_operand_order(api):
    from evidence_planner.revamp.grounded_query import intent_signature
    def signature(q):
        return intent_signature(Program(steps=[q], unresolved=[]), api.native)
    assert signature(step(operation="max")) == signature(step(operation="top_k", limit=1))
    assert signature(step(lower="15.0")) == signature(step(lower="15"))
    forward = step(operation="difference", selections=[Selection(column="c0", rows=["r1"]), Selection(column="c0", rows=["r0"])])
    reverse = forward.model_copy(update={"selections": list(reversed(forward.selections))})
    assert signature(forward) != signature(reverse)
    assert signature(step(selections=[Selection(column="c0", rows=["r0"])])) != signature(step(selections=[Selection(column="c0", rows=["r1"])]))


def test_unresolved_typed_disagreement_stops_after_one_repair(api):
    import json

    from evidence_planner.revamp.grounded_query import compile_question
    scope = dict(kind="numerical", paper_ids=["paper"], regions=["region:z"], labels=[], purpose="explanation")
    first = Program(steps=[step(selections=[Selection(column="c0", rows=["r0"])])], unresolved=[]).model_dump()
    second = Program(steps=[step(selections=[Selection(column="c0", rows=["r1"])])], unresolved=[]).model_dump()
    replies = [scope, first, second, first]
    class Provider:
        def __init__(self, **kwargs): pass
        def chat(self, messages, **kwargs):
            return {"response": {"choices": [{"message": {"content": json.dumps(replies.pop(0))}}]}}
        def close(self): pass
    _, program, info = compile_question("What latency is listed for machine 1?", api.native, provider_factory=Provider)
    assert program is None and info["status"] == "clarification"
    assert not replies


def test_complete_lookup_equivalence_preserves_limits_predicates_and_aggregation(api):
    from evidence_planner.revamp.grounded_query import intent_signature

    def signature(steps):
        return intent_signature(Program(steps=steps, unresolved=[]), api.native)

    combined = step(selections=[Selection(column="c0", rows=["r0", "r1"])])
    split = [step(selections=[Selection(column="c0", rows=[r])], limit=1) for r in ["r0", "r1"]]
    assert signature([combined]) == signature(split)
    union = combined.model_copy(update={"selections": [s.selections[0] for s in split]})
    assert signature([combined]) == signature([union])
    assert signature([combined.model_copy(update={"limit": 1})]) != signature(split)
    assert signature([combined.model_copy(update={"lower": "3"})]) != signature(split)
    assert signature([combined.model_copy(update={"count_mode": "all"})]) != signature(split)
    assert signature([combined.model_copy(update={"operation": "mean"})]) != signature(
        [s.model_copy(update={"operation": "mean"}) for s in split]
    )


def test_literal_source_predicates_execute_and_never_expand_to_all_rows(api):
    from evidence_planner.revamp.grounded_query import RowPredicate
    from evidence_planner.revamp.row_predicates import apply

    predicate = RowPredicate(column="c0", field="field:engine", values=["Mistral"])
    q = step(row_predicates=[predicate])
    apply(q, api.native)
    assert q.selections[0].rows == ["r0", "r1"]
    for route in ["N_SCAN", "N_POST", "N_ORDER"]:
        result = native_ops.execute(api, q, route)
        assert {m["row"] for m in result["measurements"]} == {"machine 0", "machine 1"}

    q = step(selections=[Selection(column="c0", rows=["r0"])], row_predicates=[predicate])
    apply(q, api.native)
    assert q.selections[0].rows == ["r0"]
    q = step(selections=[Selection(column="c0", rows=["r2"])], row_predicates=[predicate])
    with pytest.raises(ValueError, match="No source rows"):
        apply(q, api.native)
    for field, values in [("field:invented", ["Mistral"]), ("field:engine", ["mistral"])]:
        q = step(row_predicates=[RowPredicate(column="c0", field=field, values=values)])
        with pytest.raises(ValueError, match="offered literal"):
            apply(q, api.native)

    # A literal configuration column can constrain another column only through
    # exact native row identities in the same source table block.
    original = api.native.columns[api.native.aliases["c0"]]
    api.native.columns["configuration-column"] = dict(original, id="configuration-column")
    api.native.aliases["c9"] = "configuration-column"
    q = step(row_predicates=[predicate.model_copy(update={"column": "c9"})])
    apply(q, api.native)
    assert q.selections[0].rows == ["r0", "r1"]
    api.native.columns["configuration-column"]["block"] += 1
    with pytest.raises(ValueError, match="same native table block"):
        apply(step(row_predicates=[predicate.model_copy(update={"column": "c9"})]), api.native)


def test_schema_with_no_context_is_satisfiable_and_cannot_invent_context():
    from evidence_planner.revamp.schema_provider import table_schema

    payload = {
        "response_format": {
            "json_schema": {
                "schema": {
                    "$defs": {"Quote": {"properties": {"context_id": {"type": "string", "enum": []}}}},
                    "properties": {"contexts": {"type": "array", "maxItems": 12}},
                }
            }
        }
    }
    new = table_schema(payload)["response_format"]["json_schema"]["schema"]
    assert new["properties"]["contexts"]["maxItems"] == 0
    assert "enum" not in new["$defs"]["Quote"]["properties"]["context_id"]
    assert payload["response_format"]["json_schema"]["schema"]["properties"]["contexts"]["maxItems"] == 12


def test_incomplete_population_cannot_silently_become_complete_count(api):
    api.native.extraction["z"] = {"status": "partial", "errors": ["unresolved_source_cells"]}
    with pytest.raises(ValueError, match="incompletely extracted"):
        native_ops.execute(api, step(operation="count"), "N_POST")
    # An individually grounded printed cell can still be looked up.
    r = native_ops.execute(api, step(selections=[Selection(column="c0", rows=["r0"])]), "N_POST")
    assert r["measurements"][0]["value"] == "2.50"


def test_numerical_wording_copies_execution_without_model_calls(api):
    from evidence_planner.revamp.synthesis import render_numerical

    result = native_ops.execute(api, step(operation="mean"), "N_POST")
    rendered = render_numerical(result)
    assert rendered["status"] == "executed_facts"
    assert "6.25" in rendered["sentences"][0]["text"]
    assert "Contributing values: 2" in rendered["sentences"][0]["text"]
    assert rendered["sentences"][0]["quotes"][0] in rendered["sources"]["C1"]["text"]


def test_annotation_percent_is_not_primary_steps_unit_and_model_name_is_not_unit():
    assert literal_unit("SteP suc↑") is None
    fact = {
        "header": {"text": "avg #steps (↓)"},
        "row_label": {"text": "Renamed model"},
        "value": {"raw_token": "6.5−27.0%", "raw_decimal": "6.5", "unit": "steps"},
    }
    assert effective_unit(fact) == ("steps", "printed_source_unit")


def test_parameter_units_come_from_size_header_not_guessed_model_names(api):
    rid = api.native.row_aliases["r0"]
    api.native.row_cells[rid].append({"header": {"text": "Size (B)"}, "source": {"text": "2"}})
    assert api.native.field(rid, "model_size") == "2B"
    api.native.row_cells[rid][-1]["source"]["text"] = "*"
    assert api.native.field(rid, "model_size") is None
    api.native.row_cells[rid][-1] = {"header": {"text": "Training data size (B)"}, "source": {"text": "50"}}
    assert api.native.field(rid, "model_size") is None


def test_semantic_review_rejects_metric_substitution_even_with_literal_numbers():
    import json

    from evidence_planner.revamp.semantic_review import review_answer

    answer = {
        "status": "grounded_candidate",
        "sentences": [{"text": "It uses 8 steps.", "citations": ["S1"], "quotes": ["8 steps"]}],
        "sources": {"S1": {"text": "8 steps"}},
        "limitations": [],
    }

    class Provider:
        def __init__(self, **kw):
            pass

        def chat(self, messages, **kw):
            assert json.loads(messages[1]["content"])["question"] == "What is the running time?"
            return {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "supported": True,
                                        "answers_question": False,
                                        "issues": ["Steps do not establish running time."],
                                    }
                                )
                            }
                        }
                    ]
                }
            }

        def close(self):
            pass

    result = review_answer("What is the running time?", answer, provider_factory=Provider)
    assert result["status"] == "insufficient_evidence"
    assert result["sentences"] == []
    assert result["sources"] == answer["sources"]


def test_active_engine_is_independent_and_rejects_legacy_query_controls():
    from pydantic import ValidationError

    from evidence_planner.revamp.grounded_runtime import EvidenceAPI
    from evidence_planner.revamp.logical import RunRequest

    assert all(cls.__name__ != "PilotAPI" for cls in EvidenceAPI.__mro__)
    assert RunRequest.model_validate({"question": "  Find evidence  "}).question == "Find evidence"
    for payload in (
        {"question": "x", "group_id": "old-column"},
        {"question": "x", "synthesize": "false"},
        ["x"],
    ):
        with pytest.raises(ValidationError):
            RunRequest.model_validate(payload)


@pytest.mark.parametrize("supports,accepted", [([], False), (["unknown-span"], False), (["literal-span"], True)])
def test_prose_dependent_population_requires_offered_source_support(api, supports, accepted):
    import json

    from evidence_planner.revamp.grounded_query import compile_question

    literal = {"id": "literal-span", "source_id": "source_text:paper:definition", "paper_id": "paper",
               "char_span": [0, 20], "quote": "A capability definition."}
    api.native.context_resolver = lambda query, papers: ([literal], {"method": "test_source_context"})
    scope = dict(kind="numerical", paper_ids=["paper"], regions=["region:z"], labels=[], purpose="explanation",
                 needs_source_context=True, context_query="required capability definition")
    translated = Program(steps=[step()], unresolved=[], source_supports=supports).model_dump()
    replies = [scope, translated, translated]

    class Provider:
        def __init__(self, **kwargs): pass
        def chat(self, messages, **kwargs):
            return {"response": {"choices": [{"message": {"content": json.dumps(replies.pop(0))}}]}}
        def close(self): pass

    _, program, info = compile_question("Which configurations have this capability?", api.native, provider_factory=Provider)
    assert (program is not None) is accepted
    assert not replies  # Scope plus two translations, or one translation and its bounded repair.
    if accepted:
        assert info["condition_support"] == [literal]
    else:
        assert info["status"] == "clarification"


@pytest.mark.parametrize('state', ['present', 'absent'])
def test_capability_semijoin_matches_sqlite_and_does_not_stop_before_filter(api, state):
    from evidence_planner.revamp import attribute_access
    from evidence_planner.revamp.grounded_query import AttributeFilter

    records = [
        {'id': 'attribute:x', 'kind': 'attribute', 'paper_id': 'paper', 'parent_ids': [], 'data': {'name': 'feature', 'declaration_ids': ['declaration:x']}},
        {'id': 'declaration:x', 'kind': 'attribute_declaration', 'paper_id': 'paper', 'parent_ids': [], 'data': {'quote': 'An explicit source feature declaration.'}},
    ]
    for i, present in enumerate([True, False]):
        records.append({'id': f'membership:{i}', 'kind': 'attribute_membership', 'paper_id': 'paper',
            'parent_ids': ['attribute:x', f'row:z:{i}'],
            'data': {'attribute_id': 'attribute:x', 'row_id': f'row:z:{i}', 'state': present, 'declaration_ids': ['declaration:x']}})
    api.store.entries.update({r['id']: r for r in records})
    attribute_access.load(api.native, api.store)
    q = step(operation='max', limit=1, attribute_filters=[AttributeFilter(attribute_id='attribute:x', state=state)])
    with sqlite3.connect(':memory:') as db:
        db.execute('create table truth(id text, value real, feature integer)')
        db.executemany('insert into truth values (?,?,?)', [('measurement:z:0', 2.5, 1), ('measurement:z:1', 10, 0), ('measurement:z:2', None, None)])
        expected = db.execute('select id from truth where feature=? and value is not null order by value desc limit 1', (int(state == 'present'),)).fetchone()[0]
    results = [native_ops.execute(api, q, route) for route in ['N_SCAN', 'N_POST', 'N_ORDER']]
    assert all(r['signature'] == results[0]['signature'] for r in results)
    assert all(r['measurements'][0]['id'] == expected for r in results)
    assert all(r['attribute_coverage']['unknown_configurations'] == 1 for r in results)
    assert results[0]['work']['attribute_hash_build_rows'] == 2
    assert results[1]['work']['attribute_index_nested_loop_probes'] == 3
    assert all(r['evidence'][0]['kind'] == 'attribute_support' for r in results)


def test_ordered_max_does_not_hide_a_conflict_in_another_source_row(api):
    api.store.entries['measurement:z:0']['data']['source_fact']['unit_issue'] = 'header_unit_conflicts_with_value_or_model_unit'
    api.native = NativeCatalog(api.store, {'paper': {'short_name': 'Renamed source'}})
    assert api.native.columns[api.native.aliases['c0']]['excluded_counts']['ineligible'] == 1
    # The conflicting value is below the numerical maximum. Early stop must not
    # turn an invalid population into a valid ordered answer.
    for route in ['N_SCAN', 'N_POST', 'N_ORDER']:
        with pytest.raises(ValueError, match='Ranking cannot mix source units'):
            native_ops.execute(api, step(operation='max', limit=1), route)


def add_operand_attribute(api):
    from evidence_planner.revamp.attribute_access import load
    records = [
        {'id': 'attribute:t', 'kind': 'attribute', 'paper_id': 'paper', 'parent_ids': [],
         'data': {'name': 'treatment property', 'declaration_ids': ['declaration:t']}},
        {'id': 'declaration:t', 'kind': 'attribute_declaration', 'paper_id': 'paper', 'parent_ids': [],
         'data': {'quote': 'machine 1 has the treatment property.'}},
        {'id': 'membership:t', 'kind': 'attribute_membership', 'paper_id': 'paper',
         'parent_ids': ['attribute:t', 'row:z:1'],
         'data': {'attribute_id': 'attribute:t', 'row_id': 'row:z:1', 'state': True,
                  'declaration_ids': ['declaration:t']}},
    ]
    api.store.entries.update({r['id']: r for r in records})
    load(api.native, api.store)
    from evidence_planner.revamp.grounded_query import AttributeFilter
    return AttributeFilter(attribute_id='attribute:t', state='present')


def test_operand_filter_preserves_baseline_and_all_three_routes_agree(api):
    predicate = add_operand_attribute(api)
    q = step(operation='difference', selections=[
        Selection(column='c0', rows=['r1'], attribute_filters=[predicate]),
        Selection(column='c0', rows=['r0']),
    ])
    validate_program(Program(steps=[q], unresolved=[]), api.native, ['region:z'], 'Compare the latency change')
    results = [native_ops.execute(api, q, route) for route in ['N_SCAN', 'N_POST', 'N_ORDER']]
    assert all(r['signature'] == results[0]['signature'] for r in results)
    assert results[0]['analytical']['groups'][0]['value'] == '7.5'
    assert results[0]['attribute_coverage']['candidate_configurations'] == 1
    assert results[0]['work']['attribute_membership_probes'] == 1
    assert [m['row'] for m in results[0]['measurements']] == ['machine 1', 'machine 0']


def test_global_operand_filters_still_require_baseline_support(api):
    predicate = add_operand_attribute(api)
    q = step(operation='difference', attribute_filters=[predicate], selections=[
        Selection(column='c0', rows=['r1']), Selection(column='c0', rows=['r0'])])
    with pytest.raises(ValueError, match='operand lacks'):
        validate_program(Program(steps=[q], unresolved=[]), api.native, ['region:z'], 'Compare latencies')
    for route in ['N_SCAN', 'N_POST', 'N_ORDER']:
        with pytest.raises(ValueError, match='exactly one stored value'):
            native_ops.execute(api, q, route)
    q.selections[1].attribute_filters = [predicate.model_copy(update={'state': 'absent'})]
    with pytest.raises(ValueError, match='Conflicting capability'):
        validate_program(Program(steps=[q], unresolved=[]), api.native, ['region:z'], 'Compare latencies')
    q.attribute_filters = []
    api.native.attributes[predicate.attribute_id]['paper_id'] = 'another-paper'
    with pytest.raises(ValueError, match='same reporting paper'):
        validate_program(Program(steps=[q], unresolved=[]), api.native, ['region:z'], 'Compare latencies')


def test_intent_equivalence_keeps_effective_predicates_attached_to_operands(api):
    from evidence_planner.revamp.grounded_query import intent_signature
    predicate = add_operand_attribute(api)
    def sig(q):
        return intent_signature(Program(steps=[q], unresolved=[]), api.native)
    local = step(selections=[Selection(column='c0', rows=['r1'], attribute_filters=[predicate])])
    global_filter = step(selections=[Selection(column='c0', rows=['r1'])], attribute_filters=[predicate])
    assert sig(local) == sig(global_filter)
    unfiltered = local.model_copy(deep=True)
    unfiltered.selections[0].attribute_filters = []
    assert sig(local) != sig(unfiltered)
    paired = step(operation='difference', selections=[local.selections[0], Selection(column='c0', rows=['r0'])])
    swapped_filter = paired.model_copy(deep=True)
    swapped_filter.selections[0].attribute_filters = []
    swapped_filter.selections[1].attribute_filters = [predicate]
    assert sig(paired) != sig(swapped_filter)


def test_configuration_projection_ignores_only_irrelevant_carrier_column(api):
    from evidence_planner.revamp.grounded_query import intent_signature
    original = api.native.columns[api.native.aliases['c0']]
    api.native.columns['other-column'] = dict(original, id='other-column', header='Other metric')
    api.native.aliases['c9'] = 'other-column'
    def sig(**changes):
        q = step(operation='distinct', distinct_field='field:engine', count_mode='all', **changes)
        return intent_signature(Program(steps=[q], unresolved=[]), api.native)
    other = [Selection(column='c9', rows=[])]
    assert sig() == sig(selections=other)
    assert sig() == intent_signature(Program(steps=[step(operation='count_distinct',
        distinct_field='field:engine', count_mode='all')], unresolved=[]), api.native)
    assert sig() != sig(selections=[Selection(column='c9', rows=['r0'])])
    assert sig(lower='5') != sig(lower='5', selections=other)
    api.native.columns['other-column']['block'] += 1
    assert sig() != sig(selections=other)


def test_compaction_preserves_all_source_constraints_in_generated_schema(api):
    import json

    from evidence_planner.revamp.grounded_query import program_schema
    from evidence_planner.revamp.schema_compaction import compact_schema
    original = program_schema(api.native.wire(['region:z']), api.native)
    saved = deepcopy(original)
    compact = compact_schema(original)
    assert original == saved
    assert len(json.dumps(compact)) < len(json.dumps(original))

    def expanded(node, root):
        if isinstance(node, list):
            return [expanded(v, root) for v in node]
        if not isinstance(node, dict):
            return node
        if set(node) == {'$ref'}:
            return expanded(root['$defs'][node['$ref'].removeprefix('#/$defs/')], root)
        return {k: expanded(v, root) for k, v in node.items() if k != '$defs'}
    # Equality after reference expansion proves all enums, row/column branches,
    # required fields and bounds are identical, including rejected combinations.
    assert expanded(compact, compact) == expanded(original, original)


def test_cost_features_probe_only_the_filtered_operand_and_its_proof(api):
    from evidence_planner.revamp.cost_features import attach, numerical_bytes
    from evidence_planner.revamp.native_costs import work
    predicate = add_operand_attribute(api)
    records = [
        {'id': 'declaration:b', 'kind': 'attribute_declaration', 'paper_id': 'paper',
         'data': {'quote': 'An unrelated baseline property declaration.'}},
        {'id': 'membership:b', 'kind': 'attribute_membership', 'parent_ids': ['attribute:t', 'row:z:0'],
         'data': {'attribute_id': 'attribute:t', 'row_id': 'row:z:0', 'state': False,
                  'declaration_ids': ['declaration:b']}},
    ]
    api.store.entries.update({r['id']: r for r in records})
    from evidence_planner.revamp.attribute_access import load
    load(api.native, api.store)
    attach(api.native, api.store)
    q = step(operation='difference', selections=[
        Selection(column='c0', rows=['r1'], attribute_filters=[predicate]),
        Selection(column='c0', rows=['r0']),
    ])
    assert work(api, q, 'N_POST')['attribute_probes'] == 1
    assert numerical_bytes(api, q, 'N_POST')[2] == 1
    assert work(api, q, 'N_SCAN')['attribute_build_rows'] == 2


def test_full_source_contract_rejects_narrowing_and_score_missingness(api):
    from evidence_planner.revamp.grounded_query import SourceRequest, validate_source_request
    contract = SourceRequest(paper_id='paper', question='Distinct engines', original_excerpt='Distinct engines',
                             kind='numerical', population='full_source')
    query = step(operation='distinct', distinct_field='field:engine', count_mode='all')
    validate_source_request(Program(steps=[query], unresolved=[]), api.native, contract)
    for narrowed in [query.model_copy(update={'selections': [Selection(column='c0', rows=['r0'])]}),
                     query.model_copy(update={'count_mode': 'numeric'})]:
        with pytest.raises(ValueError):
            validate_source_request(Program(steps=[narrowed], unresolved=[]), api.native, contract)


def test_source_contract_cannot_silently_become_semantic(api):
    import json

    from evidence_planner.revamp.grounded_query import SourceRequest, compile_question
    class Provider:
        def __init__(self, **kwargs): pass
        def close(self): pass
        def chat(self, *args, **kwargs):
            reply = dict(kind='semantic', paper_ids=['paper'], regions=[], labels=['passage'], purpose='explanation')
            return {'response': {'choices': [{'message': {'content': json.dumps(reply)}}]}}
    request = SourceRequest(paper_id='paper', question='Exact energy?', original_excerpt='Exact energy?', kind='numerical')
    with pytest.raises(ValueError, match='contextual prose cannot replace'):
        compile_question('Exact energy?', api.native, provider_factory=Provider, source_request=request)


def test_union_population_is_rejected_before_execution(api):
    other = deepcopy(api.native.columns[api.native.aliases['c0']])
    other.update(id='other', header='Other metric (ms)', rows={})
    api.native.columns['other'] = other
    api.native.aliases['c1'] = 'other'
    query = step(operation='sum', selections=[Selection(column='c0', rows=[]), Selection(column='c1', rows=[])])
    with pytest.raises(ValueError, match='matching source headers'):
        validate_program(Program(steps=[query], unresolved=[]), api.native, ['region:z'], 'Total cost')


def test_unqualified_property_request_does_not_inherit_reporting_method_filter(api):
    from evidence_planner.revamp.grounded_query import SourceRequest, validate_source_request

    request = SourceRequest(paper_id='paper', question='Distinct engines', kind='numerical',
                            original_excerpt='Distinct engines in the source comparison', population='specified')
    narrowed = step(operation='distinct', distinct_field='field:engine', count_mode='all',
                    selections=[Selection(column='c0', rows=['r0'])])
    with pytest.raises(ValueError, match='narrowed'):
        validate_source_request(Program(steps=[narrowed], unresolved=[]), api.native, request)
    explicit = request.model_copy(update={'original_excerpt': 'Distinct engines only for machine 0'})
    validate_source_request(Program(steps=[narrowed], unresolved=[]), api.native, explicit)


def test_multisource_focus_must_copy_literal_user_text(api):
    import json

    from evidence_planner.revamp.grounded_query import compile_question

    api.native.papers['other'] = {'short_name': 'Other source'}
    regions = {'region:z': {'paper': 'paper'}, 'region:other': {'paper': 'other'}}
    api.native.scope_catalog_index = SimpleNamespace(regions=regions, retrieve=lambda *a, **kw: (
        {'papers': api.native.papers, 'source_regions': deepcopy(regions), 'source_attributes': []},
        {'candidate_catalog_complete': True}))
    question = 'Compare latency in both sources.'
    class Provider:
        def __init__(self, **kwargs): pass
        def close(self): pass
        def chat(self, *args, **kwargs):
            reply = dict(kind='semantic', paper_ids=['paper', 'other'], regions=[], labels=['passage'],
                         purpose='explanation', multi_requests=[dict(paper_id=pid, question='proxy energy',
                         original_excerpt=question, focus_excerpts=['proxy energy']) for pid in ['paper', 'other']])
            return {'response': {'choices': [{'message': {'content': json.dumps(reply)}}]}}
    with pytest.raises(ValueError, match='literal pieces'):
        compile_question(question, api.native, provider_factory=Provider)
