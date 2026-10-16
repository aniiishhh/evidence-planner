"""Frozen paired source QA: no scoring/reference files enter prediction inputs.

Development must finish before --freeze permits final predictions. Physical
baselines share each translated query, so translation and access are separable.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

from evidence_planner.language import rag_answer
from evidence_planner.provider import Voyager
from evidence_planner.readonly_store import ReadOnlyStore
from evidence_planner.server import runtime_planner
from evidence_planner.source_qa import model_input
from evidence_planner.source_references import file_sha
from evidence_planner.source_table_runtime import implementation, interpret_table, load_source_tables
from evidence_planner.vectors import VectorStore


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def signature(result):
    return hashlib.sha256(
        json.dumps({k: result[k] for k in ("columns", "rows", "answer")}, sort_keys=True).encode()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("development", "evaluation"), default="development")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    folder = root / "artifacts/source-qa-final-v1"
    folder.mkdir(parents=True, exist_ok=True)
    protocol_path = root / "docs/evaluation/source-qa-final-v1.json"
    descriptor = json.loads(Path("artifacts/semantic-corpus.json").read_text())
    automatic = json.loads(Path("artifacts/automatic-corpus.json").read_text())
    identity = dict(
        protocol="source-qa-final-v1",
        questions_sha256=file_sha("data/qa/source-qa-v1/questions.json"),
        implementation=implementation(),
        runtime_sha256=file_sha("src/evidence_planner/source_table_runtime.py"),
        runner_sha256=file_sha(__file__),
        language_sha256=file_sha("src/evidence_planner/language.py"),
        provider_sha256=file_sha("src/evidence_planner/provider.py"),
        vector_manifest_sha256=file_sha(Path(descriptor["index"]) / "manifest.json"),
        automatic_dataset_sha256=file_sha(automatic["dataset"]),
        composition_model_sha256=file_sha("artifacts/source-table-calibration-v1/model.json"),
        retrieval="Exact P05, k8, restricted to declared papers; Qwen3 embedding4B. Same retrieved text for all text answers.",
        text_reasoner="Existing qwen36-35b-a3b rag_answer, temperature0, max1400, reasoning none.",
        structured="Explicit printed Table requests use source-only metadata translation, qwen35-397b-a17b. Unsupported table contracts clarify. Other questions use identical text RAG, including charts: figure-assisted results reported separately.",
        physical_baselines="For every successfully translated source query: fixed column_scans, simple rule row_probes if explicit rows else column_scans, and calibrated cost choice. All applicable strategies checked for identical cells/order/arithmetic. Physical-only times, no end-to-end speedup claim.",
        ablations="Paired text-only versus structured source input; fixed/simple/cost physical choices. Existing frozen studies separately cover numerical, hybrid order/join, ANN breadth, reuse states and analytical operators. No claim of arbitrary semantic predicate support.",
        input_policy="Question text/paper IDs/titles only; source metadata and actual retrieved chunks. No references, task categories, scoring locators, expected values or opaque question IDs in any prompt.",
        grading="After predictions freeze, Codex review against separate pinned source references; requested-target correctness and additional support/citation failures separate. Not independent human gold. Excessive clarification is a failure on answerable cases.",
        timing="Three bounded concurrent prediction workers; sequential physical alternatives per query. Provider original timing/replay separate. Microtimings under concurrent load are diagnostics only.",
    )
    if args.freeze:
        dev = json.loads((folder / "development.json").read_text())
        if len(dev["results"]) != 20 or dev["protocol"]["questions_sha256"] != identity["questions_sha256"]:
            raise ValueError("Complete current development predictions before freezing")
        frozen = dict(identity, development_predictions_sha256=file_sha(folder / "development.json"))
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != frozen:
            raise ValueError("Settings already frozen differently")
        save(protocol_path, frozen)
        print("Final settings frozen; evaluation has not run.")
        return
    if args.split == "evaluation":
        frozen = json.loads(protocol_path.read_text())
        if {k: frozen[k] for k in identity} != identity:
            raise ValueError("Code or settings changed after final freeze")
    questions = [
        q
        for q in json.loads(Path("data/qa/source-qa-v1/questions.json").read_text())["questions"]
        if q["split"] == args.split
    ]
    papers = {p["paper_id"]: p for p in json.loads(Path("data/corpus/manifest.json").read_text())["papers"]}
    catalog = json.load(urlopen("http://127.0.0.1:8765/api/catalog"))
    output = folder / f"{args.split}.json"
    report = json.loads(output.read_text()) if output.exists() else dict(protocol=identity, results=[])
    if report["protocol"] != identity:
        raise ValueError("Existing predictions use other settings; version them")
    done = {r["question_id"] for r in report["results"]}
    numeric = runtime_planner(root).numerical
    with ReadOnlyStore(automatic["index"]) as store:
        planner = load_source_tables(root, store, numeric)
        vectors = VectorStore(descriptor["index"])

        def run(q):
            start = perf_counter()
            row = dict(question_id=q["id"])
            api = Voyager(timeout=120)
            try:
                payload = model_input(q, papers)
                t = perf_counter()
                matrix, meta = api.embed([payload["question"]], model=vectors.manifest["model"])
                row["embedding"] = dict(
                    client_ms=(perf_counter() - t) * 1000,
                    original_ms=meta["elapsed_ms"],
                    replayed=meta["replayed"],
                )
                eligible = [r["id"] for r in vectors.records if r["paper_id"] in q["paper_ids"]]
                retrieved = vectors.search(matrix[0], eligible=eligible, k=8, plan="P05", mode="exact")
                evidence = [vectors.record(h["id"]) for h in retrieved["hits"]]
                row.update(
                    retrieval=retrieved, evidence=evidence, text_rag=rag_answer(payload, evidence, api)
                )
                try:
                    intent = interpret_table(q["question"], catalog, planner, root, Voyager)
                    row["intent"] = intent
                    if intent is None:
                        row["structured"] = dict(
                            kind="text_rag",
                            answer=row["text_rag"]["answer"],
                            insufficient=row["text_rag"]["insufficient"],
                        )
                    elif intent["kind"] == "clarify":
                        row["structured"] = dict(
                            kind="clarify", answer=intent["clarification"], insufficient=True
                        )
                    else:
                        query = intent["request"]["query"]
                        result = planner.run(store, query, compare=True)
                        row["composition"] = result
                        execution = result["execution"]
                        alternatives = result["alternatives"]
                        fixed = alternatives.get("column_scans")
                        simple_name = (
                            "row_probes"
                            if query.get("rows") and "row_probes" in alternatives
                            else "column_scans"
                        )
                        simple = alternatives.get(simple_name)
                        row["physical"] = dict(
                            cost_strategy=execution["strategy"],
                            cost_execution_ms=execution["elapsed_ms"],
                            planning_ms=result["explain"]["planning_ms"],
                            fixed_ms=fixed["elapsed_ms"] if fixed else None,
                            simple_ms=simple["elapsed_ms"] if simple else None,
                            simple_strategy=simple_name,
                            signatures={k: signature(v) for k, v in alternatives.items()},
                        )
                        row["structured"] = dict(
                            kind="source_table",
                            answer={
                                k: execution[k]
                                for k in ("columns", "rows", "answer", "source_complete", "qualification")
                            },
                            insufficient=False,
                        )
                except Exception as error:
                    row["structured"] = dict(
                        kind="failure", insufficient=True, error_type=type(error).__name__
                    )
                row["status"] = "completed"
            except Exception as error:
                row.update(status="failed", error_type=type(error).__name__)
            finally:
                api.close()
            row["client_ms"] = (perf_counter() - start) * 1000
            return row

        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = {pool.submit(run, q): q for q in questions if q["id"] not in done}
                for future in as_completed(futures):
                    row = future.result()
                    report["results"].append(row)
                    report["results"].sort(key=lambda r: r["question_id"])
                    save(output, report)
                    print(
                        json.dumps(
                            dict(
                                question_id=row["question_id"],
                                status=row["status"],
                                structured=row.get("structured", {}).get("kind"),
                            )
                        ),
                        flush=True,
                    )
        finally:
            vectors.close()
    print(json.dumps(dict(output=str(output), count=len(report["results"]))), flush=True)


if __name__ == "__main__":
    main()
