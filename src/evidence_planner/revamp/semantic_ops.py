"""Exact FAISS retrieval and explicit source joins, with no legacy numerical eligibility."""

from time import perf_counter

from evidence_planner.revamp.access import Reads


def execute(api, q, plan, vector):
    started = perf_counter()
    rd = Reads(api.store)
    eligible = api.eligible_vectors(q)
    rd.work["resident_vector_metadata_rows_examined"] += len(api.vectors.records)
    found = api.vectors.search(
        vector, eligible=eligible, filters=None, k=q.limit, plan=plan.split("_")[0], mode="exact"
    )
    evidence = []
    regions = set()
    chart_regions = set(q.region_ids)
    join_links = []
    for hit in found["hits"]:
        rep = api.vectors.record(hit["id"])
        rd.work["vector_result_metadata_fetches"] += 1
        parent = rd.get(rep["parent_id"])
        chart_record = parent["kind"] in {"chart_relation", "chart_relation_coverage"}
        evidence.append(
            {
                "id": parent["id"] if chart_record else rep["id"],
                "kind": parent["kind"] if chart_record else rep["label"],
                "text": parent["data"]["text"] if chart_record else rep["content"],
                "chart_relation": parent["data"].get("relation") if chart_record else None,
                "chart_coverage": parent["data"].get("coverage") if chart_record else None,
                "score": hit["score"],
                "source": api.source(parent, rd, rep.get("record_refs", [])),
            }
        )
        if rep["label"] == "figure":
            chart_regions.update(r for r in rep.get("record_refs", []) if r.startswith("region:"))
        if q.kind == "hybrid":
            regions.update(r for r in rep.get("record_refs", []) if r.startswith("region:"))
            for link in rd.links(parent["id"]):
                if link["support_status"] == "document_source_link" and link["other_id"].startswith(
                    "region:"
                ):
                    regions.add(link["other_id"])
                    join_links.append(link)
    present = {e["id"] for e in evidence}
    for rid in sorted(chart_regions):
        if not api.chart_fact_counts.get(rid):
            continue
        for oid in rd.posting("parent", "figure:" + rid.removeprefix("region:")):
            record = rd.get(oid)
            if record["kind"] not in {"chart_relation", "chart_relation_coverage"} or oid in present:
                continue
            evidence.append({"id": oid, "kind": record["kind"], "text": record["data"]["text"],
                             "chart_relation": record["data"].get("relation"),
                             "chart_coverage": record["data"].get("coverage"),
                             "score": None, "source": api.source(record, rd)})
            present.add(oid)
            rd.work["native_chart_facts"] += 1
    measurements = []
    if q.kind == "hybrid":
        ids = (
            sorted({oid for rid in regions for oid in rd.posting("region_id", rid)})
            if plan.endswith("_POST")
            else rd.posting("kind", "measurement")
        )
        for oid in ids:
            r = rd.get(oid)
            # Exact lookup may expose an unknown unit; arithmetic will never use it implicitly.
            if (
                r["kind"] == "measurement"
                and r["data"].get("source_fact")
                and r["data"].get("region_id") in regions
            ):
                measurements.append(r)
        measurements.sort(key=lambda r: r["id"])
        rd.work["joined_regions"] = len(regions)
        rd.work["joined_measurements"] = len(measurements)
        evidence.append({"kind": "join_provenance", "links": join_links, "region_ids": sorted(regions)})
    operator_ms = (perf_counter() - started) * 1000
    started = perf_counter()
    numbers = [api.measurement(r, rd) for r in measurements]
    materialization_ms = (perf_counter() - started) * 1000
    return {
        "plan": plan,
        "evidence": evidence,
        "measurements": numbers,
        "analytical": None,
        "signature": {
            "evidence": [e["id"] for e in evidence if "id" in e],
            "measurements": [r["id"] for r in measurements],
        },
        "work": dict(rd.work),
        "vector_work": found["work"],
        "operator_ms": operator_ms,
        "materialization_ms": materialization_ms,
        "observed_ms": operator_ms + materialization_ms,
    }
