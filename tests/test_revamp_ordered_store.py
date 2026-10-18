"""An independent raw-ID ordering reference for equal numeric values."""

from evidence_planner.revamp.ordered_store import EvidenceStore


def test_equal_values_keep_raw_id_order_across_row_prefixes(tmp_path):
    def entity(kind, oid, data, parents=()):
        return {
            "id": oid,
            "kind": kind,
            "paper_id": "p",
            "data": data,
            "parent_ids": list(parents),
            "anchor_ids": [],
        }

    records = [
        entity("paper", "paper:p", {}),
        entity("region", "region:r", {}, ["paper:p"]),
        entity("row", "row:r", {}, ["region:r"]),
        entity("configuration", "configuration:c", {}, ["region:r"]),
        entity("source_page", "source_page:p:1", {"words": [{"id": "w0", "text": "0"}]}, ["paper:p"]),
    ]
    ids = ["measurement:r1:c2", "measurement:r10:c2", "measurement:r2:c2"]
    for oid in ids:
        records.append(
            entity(
                "measurement",
                oid,
                {
                    "source_numeric_eligible": True,
                    "value": {"kind": "printed", "raw_decimal": "0", "unit": "percent"},
                    "source": {"word_ids": ["w0"]},
                    "group_id": "g",
                    "row_id": "row:r",
                    "region_id": "region:r",
                    "configuration_id": "configuration:c",
                },
                ["row:r", "region:r", "configuration:c"],
            )
        )
    EvidenceStore.build(tmp_path / "db", records, [], "g")
    with EvidenceStore(tmp_path / "db") as store:
        assert store.verify(records, [])["numeric_groups"] == 1
        for direction in ["lower", "higher"]:
            assert [r["id"] for r in store.ordered("g", direction=direction)] == sorted(ids)
