"""Publish a new verified corpus generation; never mutate a live RocksDB index."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from evidence_planner.corpus_linking import publish_dataset, table_source, verify_execution
from evidence_planner.datasets import load_dataset
from evidence_planner.geometric_tables import recover_grid
from evidence_planner.grid_publication import PUBLICATION_PROTOCOL, compile_grid
from evidence_planner.grid_roles import role_input
from evidence_planner.pdf_tokens import digest, extract_region_tokens
from evidence_planner.readonly_store import ReadOnlyStore
from evidence_planner.text_indexing import atomic_json


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Point the local server descriptor at the verified new generation",
    )
    args = parser.parse_args()
    current = read("artifacts/automatic-corpus.json")
    base_path = Path(current.get("base_dataset", "data/generated/" + Path(current["index"]).name + ".json"))
    base_rows, base_entities = load_dataset(base_path)
    report_path = Path("artifacts/geometric-grid-development.json")
    report = read(report_path)
    papers = {p["paper_id"]: p for p in read("data/corpus/manifest.json")["papers"]}
    allowed = {
        (r["paper_id"], r["index"]) for r in read("data/benchmarks/pdf-table-development-v1.json")["tables"]
    }
    rows, entities, results = (
        [],
        {kind: {e["id"]: e for e in values} for kind, values in base_entities.items()},
        [],
    )
    replaced = set()
    for entry in report["results"]:
        paper = papers[entry["paper_id"]]
        if paper["split"] != "development" or (paper["paper_id"], entry["table_index"]) not in allowed:
            raise ValueError("Publication is restricted to the frozen development cohort")
        if entry["role_status"] != "complete":
            raise ValueError("Do not activate a partially classified source recovery")
        pack = read(entry["pack"])
        source = table_source(entry["source"], entry["table_index"])
        if source["sha256"] != entry["source_sha256"] or paper["sha256"] != pack["pdf_sha256"]:
            raise ValueError("Source binding changed")
        region = next(r for r in source["regions"] if r["page"] == pack["page"])
        if pack != extract_region_tokens(paper["pdf_path"], region, expected_sha256=paper["sha256"]):
            raise ValueError("PDF words changed after role interpretation")
        if recover_grid(Path(paper["pdf_path"]), pack) != entry["grid"]:
            raise ValueError("Geometric structure changed after role interpretation")
        if (
            digest(role_input(pack, entry["grid"], source["captions"]))
            != entry["role_report"]["source_input_sha256"]
        ):
            raise ValueError("Role source input changed")
        new_rows, added, refused = compile_grid(pack, entry["grid"], entry["role_report"], source, paper)
        replaced.add((paper["paper_id"], entry["table_index"]))
        rows.extend(new_rows)
        for kind, values in added.items():
            destination = entities.setdefault(kind, {})
            for value in values:
                prior = destination.get(value["id"])
                if prior is not None and prior != value:
                    if kind == "metric" and (
                        prior.get("normalized_unit", prior.get("unit")),
                        prior["direction"],
                    ) == (value["normalized_unit"], value["direction"]):
                        continue
                    if kind == "benchmark" and prior["name"] == value["name"]:
                        continue
                    if kind == "paper" and prior.get("sha256") == value.get("sha256"):
                        continue
                    raise ValueError(f"Conflicting {kind} identity in corpus merge")
                destination[value["id"]] = value
        results.append(
            {
                "paper_id": paper["paper_id"],
                "table_index": entry["table_index"],
                "observations": len(new_rows),
                "refused": refused,
                "metrics": dict(Counter(r.metric_id for r in new_rows)),
            }
        )
    old_evidence = entities.get("evidence", {})
    retained = [
        r for r in base_rows if (r.paper_id, old_evidence[r.evidence_id].get("table_index")) not in replaced
    ]
    all_rows = sorted([*retained, *rows], key=lambda r: r.id)
    if len({r.id for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate published source observations")
    entity_lists = {k: sorted(v.values(), key=lambda e: e["id"]) for k, v in entities.items()}
    code = {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in (
            "src/evidence_planner/grid_publication.py",
            "src/evidence_planner/geometric_tables.py",
            "src/evidence_planner/grid_roles.py",
            "src/evidence_planner/pdf_tokens.py",
            "src/evidence_planner/models.py",
            "src/evidence_planner/executor.py",
            "src/evidence_planner/storage.py",
            "src/evidence_planner/readonly_store.py",
        )
    }
    generation = digest(
        {
            "protocol": PUBLICATION_PROTOCOL,
            "base_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
            "source_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "code": code,
            "rows": [r.model_dump() for r in all_rows],
            "entities": entity_lists,
        }
    )[:16]
    index = Path(f"data/indexes/automatic-corpus-{generation}")
    if index.exists():
        with ReadOnlyStore(index) as store:
            checks = verify_execution(store, all_rows)
    else:
        checks = publish_dataset(index, all_rows, entity_lists)
    dataset = Path(f"data/generated/automatic-corpus-{generation}.json")
    atomic_json(
        dataset,
        {"schema": "engine-v2", "observations": [r.model_dump() for r in all_rows], "entities": entity_lists},
    )
    publication = {
        "publication_protocol": PUBLICATION_PROTOCOL,
        "index": str(index),
        "base_dataset": str(base_path),
        "dataset": str(dataset),
        "dataset_sha256": generation,
        "dataset_file_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "observations": len(all_rows),
        "papers_with_claims": len({r.paper_id for r in all_rows}),
        "reporting_groups": len({r.reporting_group for r in all_rows}),
        "metrics": dict(Counter(r.metric_id for r in all_rows)),
        "sql_plan_checks": checks,
        "new_observations": len(rows),
        "replaced_observations": len(base_rows) - len(retained),
        "source_report": str(report_path),
        "source_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "verification_code": code,
        "source_results": results,
        "qualification": "Automatically interpreted source claims. Printed unresolved scales and composite units remain distinct. Reporting groups are not verified comparison scopes; row/configuration roles and source truth remain separate from exact execution checks.",
    }
    atomic_json(f"docs/results/geometric-publication-{generation}-v1.json", publication)
    atomic_json("artifacts/geometric-publication.json", publication)
    if args.activate:
        history = Path("artifacts/history")
        history.mkdir(parents=True, exist_ok=True)
        atomic_json(history / f"automatic-corpus-{digest(current)[:16]}.json", current)
        atomic_json("artifacts/automatic-corpus.json", publication)
    print(
        json.dumps(
            {
                k: publication[k]
                for k in (
                    "index",
                    "observations",
                    "new_observations",
                    "replaced_observations",
                    "sql_plan_checks",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
