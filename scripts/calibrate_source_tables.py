"""One bounded development calibration for the new composition overhead only."""

import hashlib
import json
from pathlib import Path

from evidence_planner.readonly_store import ReadOnlyStore
from evidence_planner.server import runtime_planner
from evidence_planner.source_table_catalog import SourceTableCatalog
from evidence_planner.source_table_contracts import SourceTableQuery
from evidence_planner.source_table_planner import CompositionCosts, SourceTablePlanner
from evidence_planner.source_table_runtime import implementation
from evidence_planner.storage import dumps
from evidence_planner.text_indexing import atomic_json


def main():
    root = Path.cwd()
    target = root / "artifacts/source-table-calibration-v1"
    descriptor = json.loads((root / "artifacts/automatic-corpus.json").read_text())
    catalog = SourceTableCatalog(json.loads((root / descriptor["dataset"]).read_text()))
    numeric = runtime_planner(root).numerical
    if (target / "model.json").exists():
        m = json.loads((target / "model.json").read_text())
        if m["implementation"] != implementation() or m["generation"] != catalog.generation:
            raise ValueError("Source composition changed; preserve/version the calibration")
        print(json.dumps(dict(status="already_calibrated", model=str(target / "model.json"))))
        return
    papers = {
        p["paper_id"]: p for p in json.loads((root / "data/corpus/manifest.json").read_text())["papers"]
    }
    pairs = sorted(
        {
            (c["paper_id"], c["table_index"])
            for c in catalog.columns.values()
            if papers[c["paper_id"]]["split"] == "development"
        }
    )
    queries = []
    for pid, table in pairs:
        cols = sorted(
            [c for c in catalog.columns.values() if c["paper_id"] == pid and c["table_index"] == table],
            key=lambda c: (c["header"], c["id"]),
        )[:8]
        if len(cols) < 2:
            continue
        base = SourceTableQuery(paper_id=pid, table_indices=[table], columns=[c["id"] for c in cols], k=1000)
        available, _ = catalog.resolve(base)
        if not available:
            continue
        row = min(available, key=lambda rid: (catalog.rows[rid]["label"], rid))
        queries.extend(
            [
                base,
                base.model_copy(update=dict(rows=[row])),
                base.model_copy(update=dict(operation="rank", rank_column=cols[0]["id"], k=1)),
            ]
        )
        if len(queries) >= 24:
            break
    workload = dict(
        protocol="source-table-development-calibration-v1",
        generation=catalog.generation,
        implementation=implementation(),
        selection="First eight metadata-sorted development source tables with at least two stored columns and one eligible row; full projection, one-row projection, top-one with late projection. No evaluation labels or timing-based selection.",
        repetitions=3,
        queries=[q.model_dump() for q in queries],
    )
    target.mkdir(parents=True, exist_ok=True)
    if (target / "workloads.json").exists() and json.loads(
        (target / "workloads.json").read_text()
    ) != workload:
        raise ValueError("Development workload changed")
    atomic_json(target / "workloads.json", workload)
    samples = []
    rejected = []
    planner = SourceTablePlanner(catalog, numeric)
    with ReadOnlyStore(root / descriptor["index"]) as store:
        for index, q in enumerate(queries):
            try:
                explain = planner.choose(store, q)
                expected = None
                for candidate in explain["candidates"]:
                    for repetition in range(3):
                        r = planner.execute(store, q, candidate)
                        signature = hashlib.sha256(
                            dumps({k: r[k] for k in ("columns", "rows", "answer")})
                        ).hexdigest()
                        if expected is not None and signature != expected:
                            raise RuntimeError("Composition strategies disagree")
                        expected = signature
                        samples.append(
                            dict(
                                case=index,
                                strategy=candidate["strategy"],
                                repetition=repetition,
                                result_sha256=signature,
                                outer_work=r["outer_work"],
                                outer_elapsed_ms=r["outer_elapsed_ms"],
                                elapsed_ms=r["elapsed_ms"],
                                child_elapsed_ms=r["child_elapsed_ms"],
                                native_plans=[x["plan"] for x in r["child_executions"]],
                            )
                        )
            except ValueError as error:
                rejected.append(dict(case=index, error=str(error)))
    costs = CompositionCosts.fit(samples)
    atomic_json(target / "samples.json", dict(samples=samples, rejected=rejected))
    model = dict(
        protocol=workload["protocol"],
        generation=catalog.generation,
        implementation=implementation(),
        outer_coefficients=costs.as_dict(),
        native_coefficients=numeric.as_dict(),
        workload_sha256=hashlib.sha256((target / "workloads.json").read_bytes()).hexdigest(),
        samples_sha256=hashlib.sha256((target / "samples.json").read_bytes()).hexdigest(),
        qualification="Bounded development calibration of new composition overhead. Existing frozen native P01-P04 coefficients/operators are unchanged. No held-out source-QA accuracy or full-query speedup claim.",
    )
    atomic_json(target / "model.json", model)
    print(
        json.dumps(
            dict(
                queries=len(queries),
                physical_runs=len(samples),
                rejected=rejected,
                coefficients=costs.as_dict(),
            )
        )
    )


if __name__ == "__main__":
    main()
