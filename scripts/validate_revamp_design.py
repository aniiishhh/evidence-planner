"""Validate M2 design examples/blueprints; never publishes runtime evidence."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from evidence_planner.revamp.contracts import EvidenceBundle, QuerySpec

BASE = Path("data/revamp/contracts-v1")


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def resolve(document, ref):
    current = document
    for part in ref.removeprefix("#/").split("/"):
        current = current[int(part)] if isinstance(current, list) else current[part]
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-schemas", action="store_true")
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    for name, model in (("evidence.schema.json", EvidenceBundle), ("query.schema.json", QuerySpec)):
        schema = model.model_json_schema()
        if args.write_schemas:
            write(BASE / name, schema)
        assert read(BASE / name) == schema, f"Design schema changed: {name}"
    cases = []
    for path in sorted((BASE / "fixtures").glob("*.json")):
        raw = read(path)
        bundle = EvidenceBundle.model_validate(raw)
        assert EvidenceBundle.model_validate_json(bundle.model_dump_json()).model_dump(mode="json") == raw
        anchors = {a.id: a for a in bundle.anchors}
        for paper in bundle.papers:
            assert sha(paper.pdf_path) == paper.pdf_sha256
        documents = {}
        for anchor in bundle.anchors:
            assert sha(anchor.document_path) == anchor.document_sha256
            if anchor.crop_path:
                assert sha(anchor.crop_path) == anchor.crop_sha256
            document = documents.setdefault(anchor.document_path, read(anchor.document_path))
            resolve(document, anchor.docling_ref)
        for cell in bundle.cells:
            anchor = anchors[cell.anchor_ids[0]]
            source = resolve(documents[anchor.document_path], anchor.docling_ref)
            assert source["data"]["table_cells"][anchor.source_cell_index]["text"] == cell.raw_text
        for passage in bundle.passages:
            anchor = anchors[passage.anchor_ids[0]]
            assert " ".join(resolve(documents[anchor.document_path], ref)["text"] for ref in passage.raw_text_refs) == passage.text
        cases.append({"path": str(path), "papers": [p.id for p in bundle.papers], "measurements": len(bundle.measurements), "series": len(bundle.series), "status": "source_bound_design_example_not_extraction_accuracy"})
    blueprint = read(BASE / "question-blueprint.json")
    public = read(BASE / "questions-development.json")
    private = read(BASE / "scoring/development-blueprints.json")
    assert len(public) == len(private) == blueprint["development_drafts"]
    assert blueprint["fixed_question_target"] is None
    assert len({q["id"] for q in public}) == len(public)
    assert {q["id"] for q in public} == {q["id"] for q in private}
    assert all(set(q) == {"id", "question", "split"} and q["split"] == "development" for q in public)
    assert {f["family"]: f["development_drafts"] for f in blueprint["families"]} == dict(Counter(q["family"] for q in private))
    assert blueprint["difficulty_drafts"] == dict(Counter(q["difficulty"] for q in private))
    cohort = read("data/revamp/pilot-v1/manifest.json")
    paper_ids = {p["paper_id"] for p in cohort["papers"]}
    regions = {r["id"]: r for r in read(cohort["inventory_path"])["regions"]}
    for question in private:
        query = QuerySpec.model_validate(question["query_blueprint"])
        assert set(query.paper_ids) <= paper_ids
        for rid in question["source_region_ids"]:
            assert rid in regions and regions[rid]["paper_id"] in query.paper_ids
        for subquery in question.get("additional_queries", []):
            assert set(QuerySpec.model_validate(subquery).paper_ids) <= set(query.paper_ids)
    paths = sorted(p for p in BASE.rglob("*.json") if p.name != "manifest.json")
    paths += [Path(p) for p in (
        "src/evidence_planner/revamp/contracts.py", "scripts/validate_revamp_design.py",
        "scripts/audit_revamp_dependencies.py", "tests/test_revamp_contracts.py",
        "data/revamp/pilot-v1/manifest.json",
    )]
    report = {
        "protocol": "revamp-design-checkpoint-v2", "status": "M2_design_current_question_policy_revised_at_M3",
        "revision_of": "2fa2d7f:data/revamp/contracts-v1/manifest.json; original M2 checkpoint retained in Git",
        "qualification": "Data contracts and schema examples only; no new extraction, inference, vectors, query execution or database generation. Source literal checks do not establish general semantic correctness.",
        "cases": cases, "development_question_drafts": len(public),
        "confirmation_questions_frozen": 0,
        "confirmation_policy": "No fixed quota. Current 26 drafts are development; add only for concrete coverage gaps. Freeze any later confirmation questions/references before tuning/prediction; discuss 100-paper expansion later.",
        "files": {str(p): sha(p) for p in paths},
    }
    if args.write_manifest:
        assert (BASE / "dependency-audit.json").exists()
        write(BASE / "manifest.json", report)
    elif (BASE / "manifest.json").exists():
        assert read(BASE / "manifest.json") == report, "Design snapshot differs; preserve/version intentional changes"
    print(json.dumps({"status": "verified", "fixtures": len(cases), "development_drafts": len(public), "schema_round_trips": True, "source_bindings": True, "inference_calls": 0}))


if __name__ == "__main__":
    main()
