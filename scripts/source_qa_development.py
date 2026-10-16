"""Run only the twenty development questions through the text-only RAG baseline.

No reference answer, scoring registry or source-region locator is loaded here.
"""

import json
from pathlib import Path
from time import perf_counter

from evidence_planner.language import rag_answer
from evidence_planner.provider import Voyager
from evidence_planner.source_qa import model_input
from evidence_planner.source_references import file_sha
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vectors import VectorStore


def main():
    questions = json.loads(Path("data/qa/source-qa-v1/questions.json").read_text())["questions"]
    questions = [q for q in questions if q["split"] == "development"]
    papers = {p["paper_id"]: p for p in json.loads(Path("data/corpus/manifest.json").read_text())["papers"]}
    descriptor = json.loads(Path("artifacts/semantic-corpus.json").read_text())
    identity = {
        "protocol": "source-qa-text-rag-development-v1",
        "split": "development",
        "questions_sha256": file_sha("data/qa/source-qa-v1/questions.json"),
        "source_index_manifest": descriptor["manifest"],
        "runner_sha256": file_sha(__file__),
        "answer_adapter_sha256": file_sha("src/evidence_planner/language.py"),
        "provider_sha256": file_sha("src/evidence_planner/provider.py"),
        "retrieval": "Exact P05, k=8, restricted to the question's declared paper IDs. Embedding only the question text. No category-specific settings.",
        "model_inputs": "source_qa.model_input allowlists question and declared paper IDs/titles. Answering adds eight actual retrieved text chunks with citation IDs. No question IDs, split, category, source-region locators or reference files enter prompts.",
        "reasoner": "qwen36-35b-a3b, temperature0, reasoning_effort none, max_tokens1400, existing rag_answer prompt/schema/citation checks",
        "qualification": "Development-only diagnostic baseline. Citation ID validation does not prove source support. No evaluation predictions can run in this script.",
    }
    protocol = Path("docs/evaluation/source-qa-text-rag-development-v1.json")
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError("Development baseline changed; version rather than overwrite")
    atomic_json(protocol, identity)
    report = dict(protocol=identity, results=[])
    output = Path("artifacts/source-qa-text-rag-development-v1.json")
    vectors = VectorStore(descriptor["index"])
    api = Voyager(timeout=120)
    try:
        for q in questions:
            row = dict(question_id=q["id"])
            print(json.dumps(dict(question_id=q["id"], status="running")), flush=True)
            start = perf_counter()
            try:
                payload = model_input(q, papers)
                embedding_start = perf_counter()
                matrix, metadata = api.embed([payload["question"]], model=vectors.manifest["model"])
                row["embedding_client_ms"] = (perf_counter() - embedding_start) * 1000
                row["embedding_original_request_ms"] = metadata["elapsed_ms"]
                row["embedding_replayed"] = metadata["replayed"]
                eligible = [r["id"] for r in vectors.records if r["paper_id"] in q["paper_ids"]]
                result = vectors.search(matrix[0], eligible=eligible, k=8, plan="P05", mode="exact")
                evidence = [vectors.record(hit["id"]) for hit in result["hits"]]
                row["retrieval"] = result
                row["evidence"] = evidence
                row["answer"] = rag_answer(payload, evidence, api)
                row["status"] = "completed"
            except Exception as error:
                row.update(status="failed", error_type=type(error).__name__)
            row["client_end_to_end_ms"] = (perf_counter() - start) * 1000
            report["results"].append(row)
            atomic_json(output, report)
            print(
                json.dumps({k: row[k] for k in ("question_id", "status", "client_end_to_end_ms")}), flush=True
            )
    finally:
        api.close()
        vectors.close()
    print(json.dumps(dict(output=str(output), questions=len(report["results"]))), flush=True)


if __name__ == "__main__":
    main()
