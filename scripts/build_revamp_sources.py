"""Build/check immutable M3 source/context candidates for the pinned three-paper slice."""

import argparse
import json
from pathlib import Path

from evidence_planner.revamp.source_adapter import PROTOCOL, adapt, digest, read, sha, validate_pack

BASE = Path("data/revamp/source-context-v1")
COHORT = Path("data/revamp/pilot-v1/manifest.json")
CODE = ["src/evidence_planner/revamp/source_adapter.py", "scripts/build_revamp_sources.py"]


def write_immutable(path, value):
    encoded = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError(f"Refusing to replace immutable source candidate: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(encoded)


def build():
    cohort = read(COHORT)
    for path_key, sha_key in (("inventory_path", "inventory_sha256"), ("panel_views_path", "panel_views_sha256")):
        if sha(cohort[path_key]) != cohort[sha_key]:
            raise ValueError("Frozen cohort input changed")
    inventory = read(cohort["inventory_path"])["regions"]
    panels = read(cohort["panel_views_path"])["views"]
    papers = {p["paper_id"]: p for p in cohort["papers"]}
    bindings = {str(COHORT): sha(COHORT), **{p: sha(p) for p in CODE}}
    packs = [adapt(papers[pid], inventory, panels) for pid in cohort["first_three_paper_slice"]]
    identity = digest({"bindings": bindings, "packs": [digest(p) for p in packs]})
    folder = Path("data/revamp/generations") / f"source-context-{identity[:16]}"
    outputs = []
    for pack in packs:
        path = folder / f"{pack['paper']['paper_id']}.json"
        write_immutable(path, pack)
        outputs.append({"paper_id": pack["paper"]["paper_id"], "name": pack["paper"]["short_name"],
                        "path": str(path), "sha256": sha(path), "summary": pack["summary"]})
    report = {"protocol": PROTOCOL, "status": "M3_complete_M4_not_started", "generation_id": identity,
              "bindings": bindings, "packs": outputs,
              "qualification": "Source/context candidates only. No VLM interpretation, numerical acceptance, embeddings, database publication or new QA accuracy measurement. Nearby/label context links are candidates; absence of a detected region is not proof of absence in the PDF.",
              "question_policy": "Keep the 26 pilot development drafts; add only for concrete coverage gaps. No fixed expansion count. Broader 100-paper evaluation deferred."}
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def check():
    report = read(BASE / "manifest.json")
    for path, expected in report["bindings"].items():
        if sha(path) != expected:
            raise ValueError(f"Adapter input/code changed: {path}")
    for output in report["packs"]:
        if sha(output["path"]) != output["sha256"]:
            raise ValueError("Source pack changed")
        pack = read(output["path"])
        paper = pack["paper"]
        for path_key, hash_key in (("pdf_path", "pdf_sha256"), ("document_path", "document_sha256"),
                                   ("crop_manifest_path", "crop_manifest_sha256")):
            if sha(paper[path_key]) != paper[hash_key]:
                raise ValueError("Pinned source changed")
        for anchor in pack["anchors"]:
            if anchor.get("crop_path") and sha(anchor["crop_path"]) != anchor["crop_sha256"]:
                raise ValueError("Source crop changed")
        for panel in pack["panel_views"]:
            if sha(panel["crop"]) != panel["crop_sha256"]:
                raise ValueError("Panel crop changed")
        validate_pack(pack, read(paper["document_path"]))
        if output["summary"] != pack["summary"]:
            raise ValueError("Source pack summary changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify saved packs; no rebuild or model calls")
    args = parser.parse_args()
    report = check() if args.check else build()
    print(json.dumps({"status": report["status"], "generation": report["generation_id"],
                      "papers": [{"paper": p["name"], **p["summary"]} for p in report["packs"]]}, indent=2))


if __name__ == "__main__":
    main()
