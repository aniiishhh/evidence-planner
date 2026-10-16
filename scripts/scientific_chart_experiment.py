"""Bounded scientific chart development run, with scoring files excluded from inputs.

Extraction sees only original crops; the shared reasoner receives the frozen question
and extracted table. This script deliberately cannot launch held-out predictions.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from evidence_planner.charts import DePlot, answer_from_table, vision_table
from evidence_planner.source_references import file_sha

METHODS = ("qwen3-vl-32b", "gemma4-31b-it", "deplot")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        temporary = handle.name
    os.replace(temporary, path)


def main():
    root = Path("data/qa/source-qa-v1")
    questions = json.loads((root / "questions.json").read_text())["questions"]
    audit = json.loads((root / "audit-regions.json").read_text())
    selected = [c for c in audit["requested_charts"] if c["split"] == "development"]
    qmap = {q["id"]: q for q in questions if q["split"] == "development"}
    revision = json.loads(Path("data/benchmarks/deplot-model.json").read_text())["revision"]
    identity = {
        "protocol": "scientific-chart-development-v2",
        "split": "development",
        "methods": METHODS,
        "deplot_revision": revision,
        "adapter_sha256": file_sha("src/evidence_planner/charts.py"),
        "provider_sha256": file_sha("src/evidence_planner/provider.py"),
        "runner_sha256": file_sha(__file__),
        "questions_sha256": file_sha(root / "questions.json"),
        "audit_regions_sha256": file_sha(root / "audit-regions.json"),
        "inputs": "Original figure crops only for transcription; question plus extracted table for common qwen36-35b-a3b reasoner. No reference files, IDs, split or expected series/values in model prompts.",
        "latency": "Provider cached replay flags and original-call times retained; not new live latency when replayed. Local DePlot load separate.",
        "qualification": "Four scientific-paper development figures. Preserve failures/truncations; no held-out or general model-ranking claim.",
    }
    protocol = Path("docs/evaluation/scientific-chart-development-v2.json")
    # Refuse accidental overwrite under changed settings.
    if protocol.exists() and json.loads(protocol.read_text()) != json.loads(json.dumps(identity)):
        raise ValueError("Development chart settings changed; version the experiment")
    atomic_json(protocol, identity)
    output = Path("artifacts/scientific-chart-development-v2.json")
    report = dict(protocol=identity, results=[])
    deplot = None
    for region in selected:
        if len(region["regions"]) != 1 or len(region["question_ids"]) != 1:
            raise ValueError("This bounded protocol requires one crop and one question per figure")
        crop = region["regions"][0]
        if file_sha(crop["crop"]) != crop["image_sha256"]:
            raise ValueError("Original figure hash changed")
        question = qmap[region["question_ids"][0]]
        row = dict(
            paper_id=region["paper_id"],
            figure_index=region["index"],
            question_id=question["id"],
            image_sha256=crop["image_sha256"],
            methods={},
        )
        for method in METHODS:
            print(json.dumps(dict(paper_id=region["paper_id"], method=method, status="running")), flush=True)
            try:
                if method == "deplot":
                    if deplot is None:
                        deplot = DePlot(revision)
                        report["deplot_load_ms"] = deplot.load_ms
                    result = deplot.table(crop["crop"])
                else:
                    result = vision_table(crop["crop"], model=method)
                if result.get("table"):
                    result["qa"] = answer_from_table(result["table"], question["question"])
                row["methods"][method] = result
                print(
                    json.dumps(
                        dict(
                            method=method,
                            status="saved",
                            finish_reason=result.get("finish_reason"),
                            potentially_truncated=result.get("potentially_truncated", False),
                        )
                    ),
                    flush=True,
                )
            except Exception as error:
                # Do not emit provider error bodies or credentials. Keep every attempted case.
                row["methods"][method] = dict(status="failed", error_type=type(error).__name__)
                print(
                    json.dumps(dict(method=method, status="failed", error_type=type(error).__name__)),
                    flush=True,
                )
            atomic_json(output, dict(report, results=report["results"] + [row]))
        report["results"].append(row)
    atomic_json(output, report)
    print(
        json.dumps(
            dict(
                output=str(output),
                figures=len(report["results"]),
                attempted_methods=sum(len(r["methods"]) for r in report["results"]),
                report_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
