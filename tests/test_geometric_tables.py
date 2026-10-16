import copy
import hashlib
import json

import pymupdf
import pytest

from evidence_planner.geometric_tables import recover_grid
from evidence_planner.grid_roles import role_input, validate_roles
from evidence_planner.pdf_tokens import extract_region_tokens, model_tokens


def grid_fixture(tmp_path, shift=0, owner="AgentX"):
    path = tmp_path / f"ruled-{shift}.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=460, height=300)
        for y in (20, 55, 150, 175, 195, 265):
            page.draw_line((10 + shift, y), (420 + shift, y))
        for x, text in ((20, "Variant"), (110, "LLM"), (180, "Visual"), (260, "SiteA"), (340, "SiteB")):
            page.insert_text((x + shift, 40), text)
        page.insert_text((20 + shift, 105), "Shared")
        for y, name in ((80, "Alpha"), (105, "Beta")):
            page.insert_text((145 + shift, y), name)
        page.insert_text((110 + shift, 130), "Gamma")
        page.insert_text((180 + shift, 130), "Delta")
        page.insert_text((20 + shift, 170), owner)
        title = "Average Task Completion Times (seconds)"
        page.insert_text((310 + shift - pymupdf.get_text_length(title) / 2, 170), title)
        page.insert_text((260 + shift, 190), "SiteC")
        page.insert_text((340 + shift, 190), "SiteD")
        page.insert_text((20 + shift, 215), "Success")
        page.insert_text((20 + shift, 245), "Failed")
        for y, texts in (
            (80, ("12.30%", "4.50%")),
            (105, ("9.10%", "3.20%")),
            (130, ("8.00%", "1.10%")),
            (215, ("120", "230")),
            (245, ("140", "250")),
        ):
            for x, text in zip((275, 355), texts, strict=True):
                page.insert_text((x + shift - pymupdf.get_text_length(text) / 2, y), text)
        doc.save(path)
    region = {
        "page": 1,
        "kind": "table",
        "index": 0,
        "transform": {"pdf_rect": [10 + shift, 20, 420 + shift, 265]},
    }
    pack = extract_region_tokens(path, region, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return path, pack, recover_grid(path, pack)


def test_grid_recovers_repeated_headers_without_model_generated_values(tmp_path):
    path, pack, grid = grid_fixture(tmp_path)
    assert [len(b["rows"]) for b in grid["bands"]] == [3, 2]
    assert [[c["header"]["text"] for c in b["rows"][0]["cells"]] for b in grid["bands"]] == [
        ["SiteA", "SiteB"],
        ["SiteC", "SiteD"],
    ]
    cells = [c for b in grid["bands"] for r in b["rows"] for c in r["cells"]]
    assert len({c["value"]["token_ids"][0] for c in cells}) == 10
    assert [c["measurement"]["raw_value"] for c in cells] == [
        "12.30",
        "4.50",
        "9.10",
        "3.20",
        "8.00",
        "1.10",
        "120",
        "230",
        "140",
        "250",
    ]
    assert cells[0]["measurement"]["printed_decimal_places"] == 2
    _, _, shifted = grid_fixture(tmp_path, shift=17)
    assert [[c["measurement"] for r in b["rows"] for c in r["cells"]] for b in shifted["bands"]] == [
        [c["measurement"] for r in b["rows"] for c in r["cells"]] for b in grid["bands"]
    ]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="PDF hash"):
        recover_grid(path, pack)


def test_joint_identity_is_not_inherited_as_a_neighboring_backbone(tmp_path):
    _, _, grid = grid_fixture(tmp_path)
    first = grid["bands"][0]["rows"]
    assert [r["fields"][0]["value"]["text"] for r in first] == ["Shared"] * 3
    assert [r["spanning_fields"][0]["value"]["text"] for r in first[:2]] == ["Alpha", "Beta"]
    assert all(not r["fields"][1]["value"]["text"] and not r["fields"][2]["value"]["text"] for r in first[:2])
    assert [f["value"]["text"] for f in first[2]["fields"]] == ["Shared", "Gamma", "Delta"]
    assert not first[2]["spanning_fields"]
    assert all(not f["value"]["text"] for r in grid["bands"][1]["rows"] for f in r["fields"][1:])


def test_role_input_omits_result_values_and_binds_owners_to_their_section(tmp_path):
    _, pack, grid = grid_fixture(tmp_path)
    payload = role_input(pack, grid, ["Source caption"])
    assert "12.30" not in json.dumps(payload) and "230" not in json.dumps(payload)
    aliases = {t["text"]: w["id"] for t, w in zip(pack["tokens"], model_tokens(pack)["words"], strict=True)}
    plan = {
        "bands": [
            {
                "band": 0,
                "metric": "success",
                "row_axis": "configuration",
                "field_roles": [
                    {"field": i, "role": "method" if i == 1 else "configuration"} for i in range(3)
                ],
                "owner_tokens": [],
                "issues": [],
            },
            {
                "band": 1,
                "metric": "latency",
                "row_axis": "condition",
                "field_roles": [{"field": i, "role": "condition" if i == 0 else "ignored"} for i in range(3)],
                "owner_tokens": [aliases["AgentX"]],
                "issues": [],
            },
        ]
    }
    assert len(validate_roles(pack, grid, plan).bands) == 2
    plan["bands"][1]["owner_tokens"] = [aliases["Gamma"]]
    with pytest.raises(ValueError, match="source title"):
        validate_roles(pack, grid, plan)


def publication_fixture(tmp_path, owner="Gamma"):
    from evidence_planner.grid_roles import source_consistent_roles

    path, pack, grid = grid_fixture(tmp_path, owner=owner)
    owner_alias = next(
        w["id"]
        for t, w in zip(pack["tokens"], model_tokens(pack)["words"], strict=True)
        if t["text"] == owner and t["id"] in grid["bands"][1]["title"]["token_ids"]
    )
    raw = {
        "bands": [
            {
                "band": 0,
                "metric": "success",
                "row_axis": "configuration",
                "field_roles": [
                    {"field": i, "role": "method" if i == 1 else "configuration"} for i in range(3)
                ],
                "owner_tokens": [],
                "issues": [],
            },
            {
                "band": 1,
                "metric": "latency",
                "row_axis": "condition",
                "field_roles": [{"field": i, "role": "condition" if i == 0 else "ignored"} for i in range(3)],
                "owner_tokens": [owner_alias],
                "issues": [],
            },
        ]
    }
    normalized, repairs = source_consistent_roles(grid, raw)
    roles = {
        "grid_sha256": grid["sha256"],
        "token_pack_sha256": pack["sha256"],
        "raw_roles": raw,
        "roles": normalized,
        "source_consistency_repairs": repairs,
        "inference": {"model": "test_roles_no_network"},
    }
    source = {"captions": ["Task success rates on WebArena."], "regions": []}
    paper = {"paper_id": "fixture-v1", "sha256": pack["pdf_sha256"], "pdf_path": str(path)}
    return pack, grid, roles, source, paper


def test_publication_joins_conditions_to_the_explicit_owner_and_agrees_with_sql(tmp_path):
    from evidence_planner.corpus_linking import verify_execution
    from evidence_planner.grid_publication import compile_grid
    from evidence_planner.storage import Store

    args = publication_fixture(tmp_path)
    rows, entities, refused = compile_grid(*args)
    assert not refused and len(rows) == 10
    assert len(entities["method_configuration"]) == 3
    methods = {m["id"]: m["name"] for m in entities["method"]}
    configs = {c["id"]: c for c in entities["method_configuration"]}
    latency = [r for r in rows if r.metric_id == "latency"]
    assert len(latency) == 4
    assert {methods[configs[r.configuration_id]["method_id"]] for r in latency} == {"Gamma"}
    assert len({r.reporting_group for r in latency}) == 4  # Two sites × Success/Failed.
    assert all(r.unit == "seconds" and r.normalization_factor == "1" for r in latency)
    assert rows[0].raw_value == "12.30" and rows[0].printed_decimal_places == 2
    Store.build(tmp_path / "index", rows, entities)
    with Store(tmp_path / "index") as store:
        assert verify_execution(store, rows) == 300
    broken = copy.deepcopy(args[1])
    broken["bands"][0]["rows"][0]["cells"][0]["measurement"]["raw_value"] = "99"
    with pytest.raises(ValueError, match="integrity"):
        compile_grid(args[0], broken, *args[2:])


def test_unknown_section_owner_cannot_borrow_another_configuration(tmp_path):
    from evidence_planner.grid_publication import compile_grid

    rows, _, refused = compile_grid(*publication_fixture(tmp_path, owner="AgentX"))
    assert len(rows) == 6
    assert refused == [
        {"band": 1, "reason": "section_owner_not_a_unique_literal_configuration", "matches": 0}
    ]


def test_publication_preserves_unresolved_scales_and_metric_specific_units():
    from evidence_planner.corpus_linking import measurement
    from evidence_planner.grid_publication import source_unit

    assert source_unit("success", measurement("0.76"), "Success Rate", "", "Training split 80%", []) == (
        "source_scale_unresolved",
        "source_scale_unresolved",
        "1",
    )
    assert source_unit("success", measurement("0.76"), "Success Rate (ratio)", "", "", []) == (
        "ratio",
        "percent",
        "100",
    )
    assert (
        source_unit("tokens", measurement("250.0"), "All", "", "", ["Average tokens per step."])[0]
        == "tokens_per_step"
    )
    assert (
        source_unit(
            "tokens", measurement("250.0"), "All", "", "", ["Tokens per step and tokens per action."]
        )[0]
        == "source_scale_unresolved"
    )


def test_source_consistency_repairs_are_explicit_and_reject_nonexistent_fields(tmp_path):
    from evidence_planner.grid_roles import source_consistent_roles

    _, grid, report, _, _ = publication_fixture(tmp_path)
    raw = copy.deepcopy(report["raw_roles"])
    raw["bands"][0].update(row_axis="condition", owner_tokens=raw["bands"][1]["owner_tokens"])
    fixed, repairs = source_consistent_roles(grid, raw)
    assert fixed["bands"][0]["row_axis"] == "configuration"
    assert repairs[0]["reason"] == "explicit_method_axis_overrides_contradictory_section_owner"
    assert raw["bands"][0]["row_axis"] == "condition"  # Original output remains available.
    raw["bands"][0]["field_roles"][0]["field"] = 99
    with pytest.raises(ValueError, match="nonexistent"):
        source_consistent_roles(grid, raw)


def test_publication_verification_can_read_a_live_store_without_another_writer(tmp_path):
    from evidence_planner.corpus_linking import verify_execution
    from evidence_planner.grid_publication import compile_grid
    from evidence_planner.readonly_store import ReadOnlyStore
    from evidence_planner.storage import Store

    rows, entities, _ = compile_grid(*publication_fixture(tmp_path))
    target = tmp_path / "index"
    Store.build(target, rows, entities)
    with Store(target) as writer, ReadOnlyStore(target) as reader:
        assert reader.get(rows[0].id) == writer.get(rows[0].id)
        assert verify_execution(reader, rows) == 300
        with pytest.raises(Exception, match="(?i)read.?only"):
            reader.db[b"meta/attempted-write"] = b"forbidden"
        assert writer.db.get(b"meta/attempted-write") is None
