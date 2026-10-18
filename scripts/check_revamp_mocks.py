"""Check real native operators against independent SQLite mock truth, once per scale."""

import argparse
import json
import sqlite3
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from evidence_planner.revamp.grounded_query import Selection, Step
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import read
from evidence_planner.text_indexing import atomic_json


class ExactMean:
    def __init__(self):
        self.total, self.count = Fraction(), 0

    def step(self, value):
        if value is not None:
            self.total += Fraction(Decimal(value))
            self.count += 1

    def finalize(self):
        return str(self.total / self.count) if self.count else None


def check(descriptor):
    api = EvidenceAPI(Path.cwd(), descriptor_path=descriptor)
    truth = read(api.path / "evaluation-truth.json")  # Scoring-only, outside runtime.
    db = sqlite3.connect(":memory:")
    db.create_aggregate("exact_mean", 1, ExactMean)
    db.execute("create table truth (id text, paper text, metric text, value text, backbone text)")
    db.executemany("insert into truth values (?,?,?,?,?)", [
        (t["measurement_id"], t["paper_id"], t["metric"], t["value"], t["backbone"]) for t in truth])
    cases = []
    try:
        # Different paper positions ensure wider scales are actually exercised.
        for pid in sorted(api.papers)[::max(1, len(api.papers) // 3)]:
            alias = next(a for a, gid in api.native.aliases.items()
                         if api.native.columns[gid]["paper_id"] == pid
                         and api.native.columns[gid]["header"] == "Success (%)")
            for operation, changes in [
                ("max", {}), ("mean", {}), ("count", {"count_mode": "missing"}),
                ("mean", {"group_by": ["field:Backbone"]}),
                ("count", {"lower": "60"}),
            ]:
                q = Step(label="mock contract probe", operation=operation,
                         selections=[Selection(column=alias, rows=[])], direction="higher", limit=1,
                         lower="", upper="", lower_inclusive=False, upper_inclusive=True,
                         count_mode="numeric", group_by=[], distinct_field="value", conditions=[])
                q = q.model_copy(update=changes)
                params = (pid, "Success (%)")
                if operation == "max":
                    expected = [str(Fraction(Decimal(db.execute(
                        "select value from truth where paper=? and metric=? and value is not null order by cast(value as real) desc limit 1", params).fetchone()[0])))]
                elif q.group_by:
                    expected = sorted(db.execute("select backbone, exact_mean(value) from truth where paper=? and metric=? and value is not null group by backbone", params).fetchall())
                elif operation == "mean":
                    expected = [db.execute("select exact_mean(value) from truth where paper=? and metric=?", params).fetchone()[0]]
                else:
                    predicate = "value is null" if q.count_mode == "missing" else "cast(value as real) > 60"
                    expected = [str(db.execute(f"select count(*) from truth where paper=? and metric=? and {predicate}", params).fetchone()[0])]
                signature, routes = None, []
                for plan in api.plans(q):
                    if not plan["eligible"]:
                        continue
                    result = api.execute(q, plan["id"])
                    if signature is not None:
                        assert result["signature"] == signature
                    signature = result["signature"]
                    if operation == "max":
                        actual = [str(Fraction(Decimal(result["measurements"][0]["value"])))]
                    else:
                        groups = result["analytical"]["groups"]
                        actual = sorted((g["keys"][0], str(Fraction(int(g["numerator"]), int(g["denominator"])))) for g in groups) if q.group_by else [str(Fraction(int(g["numerator"]), int(g["denominator"]))) for g in groups]
                    assert actual == expected, (operation, actual, expected)
                    routes.append(plan["id"])
                cases.append({"paper": pid, "operation": operation, "grouped": bool(q.group_by), "routes": routes, "passed": True})
        return {"descriptor": str(descriptor), "measurements": api.manifest["measurements"],
                "cases": cases, "passed": len(cases), "qualification": "Exact native database operations checked against separate generated SQLite truth. Not a natural-language or real-paper accuracy evaluation."}
    finally:
        db.close()
        api.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("descriptors", nargs="+")
    a = p.parse_args()
    reports = [check(d) for d in a.descriptors]
    target = Path("artifacts/revamp/mock-aligned-checks.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, reports)
    print(json.dumps({"scales": [r["measurements"] for r in reports], "cases_passed": sum(r["passed"] for r in reports)}))
