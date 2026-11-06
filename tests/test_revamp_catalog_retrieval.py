from types import SimpleNamespace

from evidence_planner.revamp.catalog_retrieval import MAX_PAYLOAD_BYTES, CatalogIndex, size


def make_index(papers=100):
    catalog = SimpleNamespace(
        papers={f"p{i}": {"short_name": f"Study{i}", "title": f"Research study {i}"} for i in range(papers)},
        columns={}, attributes={}, attribute_states={}, row_data=lambda row: {},
    )
    regions = {f"region:{i}:{j}": {"paper": f"p{i}", "caption": f"Study{i} experiment {j}",
                                   "headers": ["Success (%)", "Latency (ms)"]}
               for i in range(papers) for j in range(4)}
    regions["region:99:3"]["caption"] = "Unique zephyr calibration comparison"
    return CatalogIndex(catalog, regions)


def test_hundred_paper_catalog_stays_bounded_and_finds_a_late_document():
    index = make_index()
    payload, info = index.retrieve("What latency is reported for zephyr calibration?")
    assert "region:99:3" in payload["source_regions"]
    assert info["total_regions"] == 400 and info["offered_regions"] == 12
    assert size(payload) <= MAX_PAYLOAD_BYTES
    assert not info["candidate_catalog_complete"]
    bigger, info2 = index.retrieve("What latency is reported for zephyr calibration?", round_number=1)
    assert set(payload["source_regions"]) <= bigger["source_regions"].keys()
    assert info2["offered_regions"] > 24
    assert size(bigger) <= MAX_PAYLOAD_BYTES


def test_explicit_reporting_filter_and_continuation_family_are_preserved():
    index = make_index()
    index.regions["region:99:2"]["continuation_of"] = "region:99:3"
    index = CatalogIndex(SimpleNamespace(papers=index.papers, columns={}, attributes={},
                                        attribute_states={}, row_data=lambda row: {}), index.regions)
    payload, info = index.retrieve("zephyr calibration", hinted=["p99"])
    assert set(payload["papers"]) == {"p99"}
    assert {"region:99:2", "region:99:3"} <= payload["source_regions"].keys()
    assert info["candidate_catalog_complete"]


def test_metadata_payload_has_a_hard_byte_budget_even_for_large_headers():
    index = make_index()
    for region in index.regions.values():
        region["headers"] = ["x" * 10000 for _ in range(100)]
        region["caption"] = "y" * 50000
    payload, info = index.retrieve("What latency is reported?")
    assert size(payload) <= MAX_PAYLOAD_BYTES
    assert info["offered_regions"] <= 12


def test_expansion_covers_more_than_twenty_four_regions_of_a_required_paper():
    index = make_index()
    for i in range(40):
        index.regions[f"extra:{i}"] = {"paper": "p99", "caption": "More experiment metadata", "headers": []}
    index = CatalogIndex(SimpleNamespace(papers=index.papers, columns={}, attributes={}, attribute_states={}), index.regions)
    initial, _ = index.retrieve("experiment", hinted=["p99"])
    expanded, info = index.retrieve("experiment", hinted=["p99"], round_number=1,
                                    coverage_papers=["p99"], previous_regions=initial["source_regions"])
    assert info["candidate_catalog_complete"] and info["offered_regions"] == 44
    assert set(initial["source_regions"]) <= expanded["source_regions"].keys()
    assert set(expanded["papers"]) == {"p99"}


def test_semantic_fallback_finds_a_paraphrase_and_is_cached_and_scope_safe():
    index = make_index()
    calls = []
    def semantic(question, papers):
        calls.append(papers)
        return {"regions": ["invented", "region:98:1", "region:99:3"],
                "papers": ["p98", "p99"], "info": {"status": "ok", "elapsed_ms": 5}}
    index.semantic_resolver = semantic
    first, info = index.retrieve("unmatched_paraphrase", hinted=["p99"])
    expanded, second = index.retrieve("unmatched_paraphrase", hinted=["p99"], round_number=1,
                                      previous_regions=first["source_regions"])
    assert list(first["source_regions"])[0] == "region:99:3"
    assert set(expanded["papers"]) == {"p99"} and "invented" not in expanded["source_regions"]
    assert calls == [["p99"]] and info["semantic_fallback"]["status"] == "ok"
    assert second["semantic_fallback"]["cached"] and second["semantic_fallback"]["elapsed_ms"] == 0


def test_strong_lexical_hit_needs_no_semantic_request():
    index = make_index()
    index.semantic_resolver = lambda *args: (_ for _ in ()).throw(AssertionError("Unneeded semantic call"))
    payload, info = index.retrieve("zephyr calibration")
    assert "region:99:3" in payload["source_regions"]
    assert info["semantic_fallback"]["status"] == "not_needed"


def test_byte_budget_reports_incomplete_coverage_and_expansion_preserves_sources():
    index = make_index()
    initial, _ = index.retrieve("success latency")
    expanded, info = index.retrieve("success latency", round_number=1,
                                    previous_regions=initial["source_regions"])
    assert not info["candidate_catalog_complete"] and info["omitted_regions"] > 0
    assert set(initial["source_regions"]) <= expanded["source_regions"].keys()
    assert size(expanded) <= MAX_PAYLOAD_BYTES


def test_unavailable_semantic_service_keeps_lexical_results():
    index = make_index()
    index.semantic_resolver = lambda *args: {"regions": [], "papers": [],
                                            "info": {"status": "lexical_fallback", "error_type": "ReadTimeout"}}
    payload, info = index.retrieve("unmatchedword")
    assert payload["source_regions"] and info["semantic_fallback"]["status"] == "lexical_fallback"


def test_stored_figure_labels_are_discoverable_without_measurements():
    from evidence_planner.revamp.catalog_retrieval import figure_metadata

    rid = "region:example-picture-0"
    metadata = figure_metadata([{
        "parent_ids": [rid],
        "data": {
            "region_id": "example-picture-0",
            "axes": [{"label": "Teacher Queries Needed", "side": "left", "scale": "linear",
                      "ticks": [{"text": "100"}]}],
            "series": [{"label": "Human"}, {"label": "Web Agent"}],
            "points": [{"value": "99"}],
        },
    }])
    assert metadata[rid]["axes"] == [
        {"label": "Teacher Queries Needed", "side": "left", "scale": "linear"}]
    assert metadata[rid]["legend_labels"] == ["Human", "Web Agent"]
    assert "points" not in metadata[rid]
    catalog = SimpleNamespace(
        papers={"p": {"short_name": "Example", "title": "Example study"}},
        columns={}, attributes={}, attribute_states={}, chart_metadata={}, figure_metadata=metadata,
        regions={rid: {"paper_id": "p", "data": {"original_caption": "Query efficiency"}}},
    )
    index = CatalogIndex.from_catalog(catalog)
    payload, _ = index.retrieve("Which axes appear in the teacher-query chart?")
    assert next(iter(payload["source_regions"])) == rid
    assert {"teacher", "query"} <= index.postings.keys()
    assert payload["source_regions"][rid]["chart_metadata"]["axes"][0]["label"] == "Teacher Queries Needed"


def test_legend_requests_prioritize_matching_legend_labels():
    catalog = SimpleNamespace(
        papers={"p": {"short_name": "Study", "title": "Human agent comparisons"}},
        columns={}, attributes={}, attribute_states={},
    )
    index = CatalogIndex(catalog, {
        "unrelated": {"paper": "p", "caption": "Human agent success rate group comparison",
                      "chart_metadata": {"legend_labels": ["Training", "Reference"]}},
        "target": {"paper": "p", "caption": "Evaluation",
                   "chart_metadata": {"legend_labels": ["Human", "Web Agent"]}},
    })
    payload, _ = index.retrieve("Which legend labels identify the human-versus-agent groups?")
    assert next(iter(payload["source_regions"])) == "target"
