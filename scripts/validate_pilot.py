"""Validate the source fixture and execute its independent SQLite references.

No production query plans, vector indexes, extraction models or inference calls
are run here. The output reports exactly which checks were executed.
"""
import hashlib
import json
import math
import sqlite3
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/pilot"
fixture = json.loads((DATA / "fixture.json").read_text())
manifest = json.loads((DATA / "paper-manifest.json").read_text())
queries = json.loads((DATA / "queries.json").read_text())["queries"]
db = sqlite3.connect(":memory:")
db.executescript((ROOT / "schemas/pilot.sql").read_text())
for table, rows in fixture["tables"].items():
    for row in rows:
        cols = list(row)
        db.execute(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})", [row[c] for c in cols])
assert not db.execute("PRAGMA foreign_key_check").fetchall(), "Dangling references"
assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

for paper in manifest["papers"]:
    path = ROOT / paper["pdf_path"]
    assert path.is_file(), path
    assert hashlib.sha256(path.read_bytes()).hexdigest() == paper["sha256"], path
for obs in fixture["tables"]["observation"]:
    assert Decimal(obs["raw_value"]) * Decimal(obs["normalization_factor"]) == Decimal(obs["normalized_value"]), obs["id"]
    assert obs["printed_decimal_places"] == len(obs["raw_value"].partition(".")[2])
    assert obs["is_synthetic"] == 0
for ev in fixture["tables"]["evidence"]:
    pages = db.execute("SELECT pdf_pages FROM paper WHERE id=?", (ev["paper_id"],)).fetchone()[0]
    assert 1 <= ev["page"] <= pages, ev["id"]
    json.loads(ev["locator_json"])
assert not db.execute("SELECT c.id FROM source_conflict c LEFT JOIN conflict_member m ON c.id=m.conflict_id GROUP BY c.id HAVING COUNT(m.observation_id)<2").fetchall()
assert not db.execute("SELECT o.id FROM observation o LEFT JOIN conflict_member m ON m.observation_id=o.id AND m.conflict_id=o.conflict_group WHERE o.conflict_group IS NOT NULL AND m.observation_id IS NULL").fetchall()


def equal(actual, expected):
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(equal(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, (float, int)):
        return isinstance(actual, (float, int)) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9)
    return actual == expected


results = []
for q in queries:
    result = {"id": q["id"], "question": q["question"], "qualification": q["qualification"]}
    if q["kind"] == "sql_reference":
        assert q["sql"].lstrip().upper().startswith("SELECT ")
        actual = [list(row) for row in db.execute(q["sql"]).fetchall()]
        assert equal(actual, q["expected"]), (q["id"], actual, q["expected"])
        result.update(status="reference_pass", result=actual)
    elif q["kind"] == "guard":
        if q["guard"] == "same_task_set":
            contexts = [db.execute("SELECT task_count,task_set_id FROM evaluation_context WHERE id=?", (c,)).fetchone() for c in q["contexts"]]
            assert all(contexts)
            if len({c[0] for c in contexts}) != 1:
                status = "reject_task_set_equivalence"
            elif any(c[1] is None for c in contexts) or len({c[1] for c in contexts}) != 1:
                status = "needs_task_set_review"
            else:
                status = "task_set_identity_matches_other_controls_still_require_review"
        elif q["guard"] == "same_benchmark":
            benchmarks = [db.execute("SELECT benchmark_id FROM evaluation_context WHERE id=?", (c,)).fetchone()[0] for c in q["contexts"]]
            status = "reject_incompatible_benchmarks" if len(set(benchmarks)) != 1 else "benchmark_matches_other_controls_still_require_review"
        elif q["guard"] == "resolved_conflict":
            row = db.execute("SELECT resolution_status FROM source_conflict WHERE id=?", (q["conflict_id"],)).fetchone()
            assert row
            status = "abstain_unresolved_source_conflict" if row[0] == "unresolved" else "conflict_resolved"
        else:
            raise ValueError(q["guard"])
        assert status == q["expected_status"], (q["id"], status)
        result.update(status="guard_pass", decision=status)
    elif q["kind"] == "semantic_contract":
        for cid in q["known_relevant_chunks"]:
            assert db.execute("SELECT 1 FROM text_chunk WHERE id=?", (cid,)).fetchone()
        result.update(status=q["expected_status"], candidate_relevance_labels=q["known_relevant_chunks"])
    else:
        raise ValueError(q["kind"])
    results.append(result)

summary = {
    "date": "2026-10-14", "corpus": "pilot-v0", "counts": {t: len(v) for t, v in fixture["tables"].items()},
    "pdf_hashes_valid": True, "foreign_keys_valid": True, "decimal_normalizations_valid": True,
    "reference_queries_passed": sum(x["status"] == "reference_pass" for x in results),
    "guard_checks_passed": sum(x["status"] == "guard_pass" for x in results),
    "semantic_queries_pending": sum(x["status"].startswith("pending_") for x in results),
    "planner_benchmarks_run": False, "cost_coefficients_calibrated": False,
    "annotation_status": fixture["annotation_status"], "queries": results,
}
(DATA / "reference-results.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "queries"}, indent=2))
