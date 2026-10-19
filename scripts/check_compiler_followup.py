"""Bounded compiler regression and latency follow-up; no score-driven reruns."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from dotenv import load_dotenv

from evidence_planner.revamp.fast_provider import FastProvider
from evidence_planner.revamp.grounded_query import compile_question
from evidence_planner.revamp.grounded_runtime import EvidenceAPI

OUT = Path("artifacts/revamp/compiler-followup-v1")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    load_dotenv()
    selected = {4, 6, 7, 8, 9, 13, 14, 19, 20, 21, 25}
    questions = [q for q in json.loads(Path("data/revamp/contracts-v1/questions-development.json").read_text())
                 if int(q["id"][-3:]) in selected]
    old = json.loads(Path("artifacts/revamp/finish-part6-v1/manifest.json").read_text())
    questions += [q for q in old["questions"] if q["id"] in {"FRESH-02", "FRESH-04"}]
    questions += [
        {"id": "NEW-01", "question": "Excluding human participants, which three configurations have the highest overall success rates in WebArena's main prompting comparison?"},
        {"id": "NEW-02", "question": "For each backbone in WALT's Classifieds ablation, compute the average success rate across its configurations and tell me how many configurations contribute."},
    ]
    manifest = {"questions": questions,
        "bindings": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [Path(__file__), *sorted(Path("src/evidence_planner/revamp").glob("*.py"))]},
        "policy": "One fresh run per prompt. Three serial-compilation controls use the same code/model/checks, separately saved. Existing development refs score only; no answer targets enter runtime. Prior QA results remain unchanged."}
    path = OUT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Frozen follow-up changed; preserve existing predictions")
    save(path, manifest)
    api = EvidenceAPI(Path.cwd(), descriptor_path="data/revamp/composite-units-v2/searchable.json")
    original, calls = FastProvider.request, []

    def tracked(provider, endpoint, payload, **kwargs):
        raw = original(provider, endpoint, payload, **(kwargs | {"replay": False}))
        calls.append({"elapsed_ms": raw["elapsed_ms"], "usage": raw["response"].get("usage", {}),
                      "replayed": raw["replayed"], "model": raw["response"].get("model")})
        return raw

    def serial(question):
        started, before = perf_counter(), len(calls)
        try:
            scope, program, info = compile_question(question["question"], api.native, parallel_compilation=False)
            response = {"scope": scope.model_dump(), "program": program.model_dump() if program else None,
                        "resolution": info}
        except (ValueError, RuntimeError) as error:
            response = {"error_type": type(error).__name__, "message": str(error)[:300]}
        save(OUT / "responses" / (question["id"] + "-serial.json"),
             {"id": question["id"], "wall_ms": (perf_counter()-started)*1000,
              "response": response, "model_calls": calls[before:]})

    try:
        with patch.object(FastProvider, "request", tracked):
            for question in questions:
                qid = question["id"]
                path = OUT / "responses" / (qid + ".json")
                if path.exists():
                    continue
                control = qid in {"RDEV-004", "RDEV-006", "RDEV-007"}
                if control and qid != "RDEV-006":
                    serial(question)
                started, before = perf_counter(), len(calls)
                try:
                    response = api.run({"question": question["question"], "synthesize": True})
                except Exception as error:
                    response = {"status": "run_error", "error_type": type(error).__name__, "message": str(error)[:300]}
                record = {"id": qid, "question": question["question"], "response": response,
                          "wall_ms": (perf_counter()-started)*1000, "model_calls": calls[before:]}
                save(path, record)
                print(json.dumps({"id": qid, "status": response.get("status"), "selected": response.get("selected"),
                    "seconds": round(record["wall_ms"]/1000, 2), "calls": len(calls)-before,
                    "answer": " ".join(s["text"] for s in (response.get("answer") or {}).get("sentences", [])),
                    "message": response.get("message")}), flush=True)
                if control and qid == "RDEV-006":
                    serial(question)
    finally:
        api.close()


if __name__ == "__main__":
    main()
