"""SQL oracle for all automatic-source scopes under the published predicate.

This checks execution against frozen model decisions, never semantic truth.
It builds a separate mirror so the live automatic RocksDB writer is untouched.
"""

import hashlib
import json
import sqlite3
from pathlib import Path

from evidence_planner.hybrid import HybridQuery, hybrid_execute
from evidence_planner.method_policy_runtime import verified_method_policy
from evidence_planner.models import Query
from evidence_planner.storage import Store
from evidence_planner.text_indexing import atomic_json


def main():
    root = Path.cwd()
    published = json.loads(Path("artifacts/semantic-predicates-automatic.json").read_text())
    corpus = json.loads(Path("artifacts/automatic-corpus.json").read_text())
    dataset = json.loads(Path(corpus["dataset"]).read_text())
    from evidence_planner.models import Observation

    rows = [Observation.model_validate(r) for r in dataset["observations"]]
    path = root / "data/indexes" / ("automatic-semantic-verify-" + published["generation"])
    if not path.exists():
        Store.build(path, rows, dataset["entities"])
    vectors = json.loads((root / "artifacts/semantic-corpus.json").read_text())["manifest"]
    db = sqlite3.connect(":memory:")
    db.execute(
        "create table claims(id text,scope text,metric text,value real,cfg text,agent text,conflict int)"
    )
    db.executemany(
        "insert into claims values(?,?,?,?,?,?,?)",
        [
            (r.id, r.reporting_group, r.metric_id, r.value, r.configuration_id, r.agent_kind, int(r.conflict))
            for r in rows
        ],
    )
    checks, queries, examples = 0, 0, []
    try:
        with Store(path) as store:
            policy, links = verified_method_policy(root, store, vectors)
            policy.attach(store)
            db.execute("create table labels(cfg text primary key, decision text)")
            db.executemany(
                "insert into labels values(?,?)", [(k, v["decision"]) for k, v in policy.entries.items()]
            )
            groups = sorted({(r.reporting_group, r.metric_id) for r in rows})
            for scope, metric in groups:
                for direction in ("higher", "lower"):
                    for distinct in (False, True):
                        for machine in (False, True):
                            q = Query(
                                reporting_group=scope,
                                metric_id=metric,
                                k=3,
                                direction=direction,
                                filters={"agent_kind": "machine"} if machine else {},
                            )
                            hq = HybridQuery(
                                numerical=q,
                                predicate_id=policy.predicate_id,
                                policy_generation=policy.generation,
                                distinct_configurations=distinct,
                            )
                            order = "desc" if direction == "higher" else "asc"
                            source = (
                                "select c.* from claims c join labels p on c.cfg=p.cfg "
                                "where c.scope=? and c.metric=? and c.conflict=0 and p.decision='true'"
                            )
                            if machine:
                                source += " and c.agent='machine'"
                            if distinct:
                                statement = (
                                    "select id from (select id,value,row_number() over "
                                    f"(partition by cfg order by value {order},id asc) as rank from ({source})) "
                                    f"where rank=1 order by value {order},id asc limit 3"
                                )
                            else:
                                statement = f"select id from ({source}) order by value {order},id asc limit 3"
                            expected = [r[0] for r in db.execute(statement, (scope, metric))]
                            for plan in ("P09", "P10"):
                                for join in ("index_nested_loop", "hash_semijoin"):
                                    result = hybrid_execute(store, hq, policy, plan, join=join)
                                    if result["ids"] != expected:
                                        raise AssertionError(
                                            (hq.model_dump(), plan, join, result["ids"], expected)
                                        )
                                    checks += 1
                            queries += 1
                            if expected and direction == "higher" and distinct and machine:
                                examples.append(
                                    {
                                        "query": hq.model_dump(),
                                        "expected_ids": expected,
                                        "configurations": [
                                            next(r.configuration_id for r in rows if r.id == oid)
                                            for oid in expected
                                        ],
                                    }
                                )
            report = {
                "status": "complete",
                "predicate_generation": policy.generation,
                "numerical_generation": json.loads(store.db[b"meta/manifest"])["sha256"],
                "queries": queries,
                "physical_plan_checks": checks,
                "groups": len(groups),
                "nonempty_demo_queries": len(examples),
                "examples": examples,
                "policy_manifest_sha256": published["manifest_sha256"],
                "verification_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "qualification": "Independent SQLite membership, distinct-configuration ranking and ordering under the published frozen model decisions. Does not establish source extraction or semantic predicate accuracy.",
            }
            atomic_json(Path("artifacts/automatic-hybrid-verification.json"), report)
            print(json.dumps({k: v for k, v in report.items() if k != "examples"}), flush=True)
    finally:
        db.close()


if __name__ == "__main__":
    main()
