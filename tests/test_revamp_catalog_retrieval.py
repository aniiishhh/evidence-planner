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
    assert info2["offered_regions"] == 24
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
