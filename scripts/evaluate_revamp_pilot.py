"""Freeze predictions from the common HTTP API; source references never enter inference."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import time

import httpx


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def evaluate(url, output):
    qpath = Path("data/revamp/contracts-v1/questions-development.json")
    reference_path = Path("data/revamp/qa-v1/references.json")
    references = json.loads(reference_path.read_text())
    if references["bindings"][str(qpath)] != sha(qpath):
        raise ValueError("Frozen question list changed")
    questions = json.loads(qpath.read_text())
    catalog = httpx.get(url + "/api/catalog", timeout=30)
    catalog.raise_for_status()
    startup = catalog.json()
    identity = {
        "questions_sha256": sha(qpath),
        "references_sha256": sha(reference_path),
        "generation_id": startup["generation_id"],
        "implementation": {str(p): sha(p) for p in sorted(Path("src/evidence_planner/revamp").glob("*.py"))},
        "script_sha256": sha(__file__),
    }
    path = Path(output)
    predictions = []
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["bindings"] != identity:
            raise ValueError("Use a fresh output path for a different generation/implementation")
        predictions = saved["predictions"]
    completed = {p["id"] for p in predictions}
    with httpx.Client(timeout=300) as client:
        for question in questions:
            if question["id"] in completed:
                continue
            start = time()
            # Only the public question text enters the actual dispatcher.
            request = {"question": question["question"], "synthesize": True}
            try:
                response = client.post(url + "/api/run", json=request)
                result = response.json()
                if response.is_error:
                    result = {
                        "status": "request_error",
                        "http_status": response.status_code,
                        "error": result.get("error", "API request failed"),
                    }
            except (httpx.HTTPError, ValueError) as error:
                result = {"status": "request_error", "error_type": type(error).__name__}
            predictions.append(
                {
                    "id": question["id"],
                    "question": question["question"],
                    "wall_seconds": time() - start,
                    "response": result,
                }
            )
            save(path, {"bindings": identity, "predictions": predictions})
            print(
                json.dumps(
                    {
                        "id": question["id"],
                        "status": result.get("status"),
                        "plan": result.get("selected"),
                        "answer": (result.get("answer") or {}).get("status"),
                    }
                ),
                flush=True,
            )
    score(path, references, identity, predictions)


def score(path, references, identity, predictions):
    # Retrieval and lexical diagnostics are proxies, not scientific-answer accuracy.
    diagnostics = []
    for prediction, ref in zip(predictions, references["questions"], strict=True):
        if prediction["id"] != ref["id"]:
            raise ValueError("Question order changed")
        response = prediction["response"]
        result = response.get("result") or {}
        evidence = [*result.get("evidence", []), *result.get("measurements", [])]
        regions = {((e.get("source") or {}).get("region_id") or "").removeprefix("region:") for e in evidence}
        expected = set(ref["source_region_ids"])
        answer = response.get("answer") or {}
        text = " ".join(s["text"] for s in answer.get("sentences", []))
        diagnostics.append(
            {
                "id": ref["id"],
                "expected_refusal": ref["expected_refusal"],
                "api_status": response.get("status"),
                "answer_status": answer.get("status"),
                "source_region_hit": bool(regions & expected),
                "retrieved_regions": sorted(regions),
                "required_number_strings_in_final_text": all(n in text for n in ref["required_numbers"])
                if ref["required_numbers"]
                else None,
                "final_text": text,
                "computation": result.get("analytical"),
                "message": response.get("message"),
            }
        )
    report = {
        "bindings": identity,
        "questions": len(predictions),
        "status_counts": dict(Counter(p["response"].get("status") for p in predictions)),
        "routes": dict(
            Counter(p["response"].get("selected") for p in predictions if p["response"].get("selected"))
        ),
        "qualification": "Development diagnostics. Region hits and number-string matches do not prove correct attribution, completeness or semantic entailment. Expected refusals are separate from answerable questions.",
        "diagnostics": diagnostics,
    }
    save(path.with_name(path.stem + "-diagnostics.json"), report)
    print(json.dumps({k: report[k] for k in ("questions", "status_counts", "routes")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", default="artifacts/revamp/qa-v1/predictions.json")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.score_only:
        path = Path(args.output)
        saved = json.loads(path.read_text())
        refs = json.loads(Path("data/revamp/qa-v1/references.json").read_text())
        score(path, refs, saved["bindings"], saved["predictions"])
    else:
        evaluate(args.url.rstrip("/"), args.output)
