"""Bounded capability-operator checks against separate generated SQLite truth."""

import argparse
import json
import sqlite3
from fractions import Fraction
from pathlib import Path

from check_revamp_mocks import ExactMean

from evidence_planner.revamp.grounded_query import AttributeFilter, Selection, Step
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import read, sha
from evidence_planner.text_indexing import atomic_json


def check(descriptor, small=False):
    staged = read(Path(descriptor).parent / "stage.json")
    truth_path = Path(staged["scoring_truth_path"])
    source_manifest = read(truth_path.parent / "manifest.json")
    if sha(truth_path) != source_manifest["files"]["evaluation-truth.json"]:
        raise ValueError("Scoring-only generator truth changed")
    truth = read(truth_path)
    api = EvidenceAPI(Path.cwd(), descriptor_path=descriptor)
    db = sqlite3.connect(":memory:")
    db.create_aggregate("exact_mean", 1, ExactMean)
    db.execute("create table truth(id text,paper text,value text,planning text,memory text)")
    db.executemany(
        "insert into truth values (?,?,?,?,?)",
        [
            (
                t["measurement_id"],
                t["paper_id"],
                t["value"],
                None if t["planning"] == "unknown" else t["planning"],
                t["memory"],
            )
            for t in truth
            if t["metric"] == "Success (%)"
        ],
    )
    cases = []
    specs = [
        ("max", [("Planning", "hierarchical", "present")], "numeric"),
        ("mean", [("Planning", "hierarchical", "absent")], "numeric"),
        ("mean", [("Planning", "hierarchical", "present"), ("Memory", "episodic", "present")], "numeric"),
        ("count", [("Planning", "search", "present")], "numeric"),
        ("count", [("Memory", "retrieval", "present")], "missing"),
        ("max", [("Memory", "none", "absent")], "numeric"),
    ]
    targets = [sorted(api.papers)[0]] if small else [sorted(api.papers)[0], sorted(api.papers)[-1]]
    try:
        for i, pid in enumerate(targets):
            alias = next(
                a
                for a, g in api.native.aliases.items()
                if api.native.columns[g]["paper_id"] == pid
                and api.native.columns[g]["header"] == "Success (%)"
            )
            selected = specs if small else [specs[2 if i else 0]]
            for operation, conditions, count_mode in selected:
                predicates = []
                sql = []
                params = []
                for field, value, state in conditions:
                    aid = next(
                        a
                        for a, r in api.native.attributes.items()
                        if r["paper_id"] == pid
                        and r["data"]["field_header"] == field
                        and r["data"]["field_value"] == value
                    )
                    predicates.append(AttributeFilter(attribute_id=aid, state=state))
                    sql.append(field.lower() + (" = ?" if state == "present" else " <> ?"))
                    params.append(value)
                predicate = " and ".join(sql)
                numeric = "value is null" if count_mode == "missing" else "value is not null"
                base_params = [pid, *params]
                expected_unknown = db.execute(
                    f"select count(*) from truth where paper=? and ({predicate}) is null", base_params
                ).fetchone()[0]
                expected_supported = db.execute(
                    f"select count(*) from truth where paper=? and ({predicate})", base_params
                ).fetchone()[0]
                if operation == "max":
                    expected = db.execute(
                        f"select id from truth where paper=? and ({predicate}) and {numeric} order by cast(value as real) desc,id asc limit 1",
                        base_params,
                    ).fetchone()[0]
                elif operation == "mean":
                    expected = db.execute(
                        f"select exact_mean(value) from truth where paper=? and ({predicate}) and {numeric}",
                        base_params,
                    ).fetchone()[0]
                else:
                    expected = str(
                        db.execute(
                            f"select count(*) from truth where paper=? and ({predicate}) and {numeric}",
                            base_params,
                        ).fetchone()[0]
                    )
                q = Step(
                    label="generated capability oracle",
                    operation=operation,
                    selections=[Selection(column=alias, rows=[])],
                    direction="higher",
                    limit=1,
                    lower="",
                    upper="",
                    lower_inclusive=True,
                    upper_inclusive=True,
                    count_mode=count_mode,
                    group_by=[],
                    distinct_field="value",
                    conditions=[],
                    attribute_filters=predicates,
                )
                signature = None
                routes = []
                for plan in api.plans(q):
                    if not plan["eligible"]:
                        continue
                    result = api.execute(q, plan["id"])
                    if signature is not None:
                        assert signature == result["signature"]
                    signature = result["signature"]
                    coverage = result["attribute_coverage"]
                    assert coverage["unknown_configurations"] == expected_unknown
                    assert coverage["supported_matching_configurations"] == expected_supported
                    if operation == "max":
                        actual = result["measurements"][0]["id"]
                    else:
                        group = result["analytical"]["groups"][0]
                        actual = str(Fraction(int(group["numerator"]), int(group["denominator"])))
                    assert actual == expected, (operation, actual, expected)
                    routes.append(plan["id"])
                cases.append(
                    {
                        "paper": pid,
                        "operation": operation,
                        "conditions": conditions,
                        "count_mode": count_mode,
                        "unknown_configurations": expected_unknown,
                        "supported_configurations": expected_supported,
                        "routes": routes,
                        "passed": True,
                    }
                )
        return {
            "descriptor": descriptor,
            "generation_id": api.descriptor["generation_id"],
            "cases": cases,
            "passed": len(cases),
            "qualification": "Independent SQLite results and capability coverage. Not natural-language/scientific accuracy or a latency benchmark.",
        }
    finally:
        db.close()
        api.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("descriptors", nargs="+")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    reports = []
    for descriptor in args.descriptors:
        r = check(descriptor, small="/1000/" in descriptor)
        reports.append(r)
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(target, reports)
        print(json.dumps({"descriptor": descriptor, "cases_passed": r["passed"]}), flush=True)
