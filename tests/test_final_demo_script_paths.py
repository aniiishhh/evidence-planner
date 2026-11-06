import json
import sys
from pathlib import Path

import faiss


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts import evaluate_final_demo as evaluate
from scripts import replay_final_demo_routes as replay
from scripts import report_final_demo as report
from evidence_planner.revamp.source_adapter import read, sha


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def test_versioned_directories_accept_explicit_output_paths(tmp_path):
    assert evaluate.evaluation_root("v2") == evaluate.ROOT.parent / "evaluation-v2"
    assert replay.evaluation_root("v2") == replay.EVALUATION.parent / "evaluation-v2"
    assert replay.replay_root("v2") == replay.REPLAY.parent / "route-replay-v2"
    assert report.evaluation_root("v2") == report.ARTIFACT_ROOT / "evaluation-v2"
    assert report.replay_root("v2") == report.ARTIFACT_ROOT / "route-replay-v2"

    custom = tmp_path / "custom-evaluation"
    assert evaluate.evaluation_root("v2", custom) == custom
    assert replay.evaluation_root("v2", custom) == custom
    assert replay.replay_root("v2", custom) == custom
    assert report.evaluation_root("v2", custom) == custom
    assert report.replay_root("v2", custom) == custom


def test_reuse_text_baseline_rebinds_all_saved_predictions_and_judgments(tmp_path):
    source_root = tmp_path / "evaluation-v1"
    target_root = tmp_path / "evaluation-v2"
    questions = evaluate.validate_workload(read(evaluate.WORKLOAD))
    policy = (
        "Curated source-supported demonstration, frozen before this run. One fresh answer per variant/question "
        "and one source-grounded automatic judgment. No cross-paper numerical comparisons; broad discovery "
        "may cite separate papers. Only NL question text enters the engine; reference/mode/route intent never "
        "enters compilation. Text RAG sees literal passages only and constrained citation IDs. "
        "Engine actual chart evidence mode is observed, not supplied. All failures retained. "
        "No score-driven retries. Inference latency under concurrent workers is descriptive. "
        "Physical alternative timing is a separate replay, not extra hidden answer work."
    )
    source_manifest = {
        "questions": questions,
        "workload_sha256": sha(evaluate.WORKLOAD),
        "descriptor_sha256": sha(evaluate.DESCRIPTOR),
        "model": evaluate.MODEL,
        "provider": evaluate.PROVIDER,
        "script_sha256": evaluate.V1_EVALUATOR_SHA256,
        "code": {
            "src/evidence_planner/revamp/corpus_evaluation.py": sha(
                "src/evidence_planner/revamp/corpus_evaluation.py"
            )
        },
        "faiss_threads": faiss.omp_get_max_threads(),
        "policy": policy,
    }
    write_json(source_root / "manifest.json", source_manifest)
    source_manifest_sha = sha(source_root / "manifest.json")
    write_json(source_root / "complete.json", {
        "questions": 80,
        "manifest_sha256": source_manifest_sha,
    })

    target_manifest = {
        **source_manifest,
        "version": "v2",
        "source_comparison_policy": policy,
        "policy": policy.replace(
            "One fresh answer per variant/question and one source-grounded automatic judgment.",
            "One fresh engine answer and judgment per question; validated text answers and judgments are reused.",
        ),
    }
    write_json(target_root / "manifest.json", target_manifest)
    target_manifest_sha = sha(target_root / "manifest.json")

    for question in questions:
        name = evaluate.digest(question["id"])[:20] + ".json"
        saved_path = source_root / "text" / name
        saved = {
            "id": question["id"],
            "category": question["category"],
            "question": question["question"],
            "variant": "text",
            "manifest_sha256": source_manifest_sha,
            "response": {"status": "ok", "answer": {}, "sources": {}},
            "wall_ms": 123.5,
            "model_calls": [{"usage": {"cost": 0.001}}],
            "operations": [],
        }
        write_json(saved_path, saved)
        prediction_sha = sha(saved_path)
        write_json(source_root / "judgments" / "text" / name, {
            "id": question["id"],
            "prediction_sha256": prediction_sha,
            "input_binding": evaluate.judgment_binding(
                source_manifest_sha, question, "text", prediction_sha
            ),
            "assessment": {"grade": "partial"},
        })

    original_prediction_hash = sha(source_root / "text" / (evaluate.digest(questions[0]["id"])[:20] + ".json"))
    evaluate.reuse_text_baseline(source_root, target_root, target_manifest, target_manifest_sha)

    name = evaluate.digest(questions[0]["id"])[:20] + ".json"
    rebound = read(target_root / "text" / name)
    rebound_sha = sha(target_root / "text" / name)
    judgment = read(target_root / "judgments" / "text" / name)
    assert rebound["manifest_sha256"] == target_manifest_sha
    assert rebound["wall_ms"] == 123.5
    assert rebound["model_calls"] == [{"usage": {"cost": 0.001}}]
    assert rebound["timing_provenance"]["kind"] == "reused"
    assert judgment["prediction_sha256"] == rebound_sha
    assert judgment["input_binding"] == evaluate.judgment_binding(
        target_manifest_sha, questions[0], "text", rebound_sha
    )
    assert sha(source_root / "text" / name) == original_prediction_hash


def test_markdown_reports_fresh_vs_reused_timing_and_numeric_subcategories(tmp_path):
    rows = [
        {
            "id": "direct",
            "category": "numerical",
            "subcategory": "sum",
            "engine": {"grade": "complete", "wall_ms": 1000, "timing_origin": "fresh"},
            "text": {"grade": "partial", "wall_ms": 1500, "timing_origin": "reused from evaluation-v1"},
        },
        {
            "id": "linked",
            "category": "numerical",
            "subcategory": "semantic_linked_measurement",
            "engine": {"grade": "partial", "wall_ms": 2000, "timing_origin": "fresh"},
            "text": {"grade": "complete", "wall_ms": 2500, "timing_origin": "reused from evaluation-v1"},
        },
    ]
    result = {
        "version": "v2",
        "manifest_sha256": "manifest-v2",
        "timing_provenance": {"engine": "fresh for this evaluation", "text": "reused from manifest v1"},
        "overall": {
            variant: {
                "questions": 2,
                "grades": {"complete": 1, "partial": 1},
                "median_seconds": 1.5 if variant == "engine" else 2.0,
                "timing_origin": "fresh" if variant == "engine" else "reused from evaluation-v1",
            }
            for variant in ("engine", "text")
        },
        "rows": rows,
    }
    content = report.render(
        result,
        evaluation_run=tmp_path / "evaluation-v2",
        replay_path=tmp_path / "route-replay-v2" / "report.json",
    )
    assert "1.50 (fresh)" in content
    assert "2.00 (reused from evaluation-v1)" in content
    assert "Text RAG answers and judgments were reused" in content
    assert "direct_calculation | Grounded engine | 1 | 1/0/0/0/0" in content
    assert "semantic_linked_measurement | Grounded engine | 1 | 0/1/0/0/0" in content
