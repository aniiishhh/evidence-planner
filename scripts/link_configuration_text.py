"""Resumable source-only method links, development first then frozen publication.

No QA files are read. The model sees printed metadata and immutable passages.
Publishing writes an immutable predicate manifest; the live writer attaches it
on restart only after verifying each configuration content hash.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from evidence_planner.method_links import (
    POLICY,
    PREDICATE,
    PROMPT,
    PROTOCOL,
    RETRIEVAL_TEXT,
    candidate_records,
    classify,
    digest,
    identity,
    mentions,
    source_input,
)
from evidence_planner.provider import Voyager
from evidence_planner.readonly_store import ReadOnlyStore
from evidence_planner.storage import prefix, segment
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vectors import VectorStore

PROTOCOL_PATH = Path("docs/evaluation/configuration-links-protocol-v1.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binding(dataset, vectors, descriptor):
    return {
        "protocol": PROTOCOL,
        "dataset_file_sha256": sha(descriptor["dataset"]),
        "observation_generation": json.loads(Path(descriptor["dataset"]).read_text())["schema"],
        "vector_generation": vectors.manifest["sha256"],
        "policy_sha256": digest(POLICY),
        "prompt_sha256": digest(PROMPT),
        "retrieval_text_sha256": digest(RETRIEVAL_TEXT),
        "implementation": {
            "method_links.py": sha("src/evidence_planner/method_links.py"),
            "link_configuration_text.py": sha(__file__),
        },
    }


def select_evidence(subject, vectors, query, allowed):
    candidates = candidate_records(subject, vectors.records, allowed_papers=allowed)
    if not candidates:
        return [], {"candidates": 0, "retrieval_ms": 0.0}
    started = perf_counter()
    hits = vectors.search(query, eligible=[r["id"] for r in candidates], k=4, plan="P05")["hits"]
    selected = [vectors.records[vectors.positions[h["id"]]] for h in hits]
    definitions = [
        r
        for r in candidates
        if r["paper_id"] == subject["own_title_paper_id"]
        and mentions(r["content"], subject["target_alias"])
        and re.search(
            r"\b(?:we|our)\b.{0,120}\b(?:present|propos|introduc|develop|design|method|agent|system)",
            r["content"],
            re.I,
        )
    ]
    for row in definitions[:2]:
        if row["id"] not in {r["id"] for r in selected}:
            selected.append(row)
    return selected, {"candidates": len(candidates), "retrieval_ms": (perf_counter() - started) * 1000}


def run(args):
    descriptor = json.loads(Path("artifacts/automatic-corpus.json").read_text())
    dataset = json.loads(Path(descriptor["dataset"]).read_text())
    papers = dataset["entities"]["paper"]
    by_paper = {p["paper_id"]: p for p in papers}
    by_method = {m["id"]: m for m in dataset["entities"]["method"]}
    reporting = defaultdict(set)
    for row in dataset["observations"]:
        reporting[row["configuration_id"]].add(row["paper_id"])
    vector_report = json.loads(Path("artifacts/semantic-corpus.json").read_text())
    with_vector = VectorStore(vector_report["index"])
    try:
        expected = binding(dataset, with_vector, descriptor)
        if args.phase != "development":
            protocol = json.loads(PROTOCOL_PATH.read_text())
            if protocol["binding"] != expected:
                raise ValueError("Source-link implementation/input changed after freeze")
        else:
            protocol = None
        configs = sorted(dataset["entities"]["method_configuration"], key=lambda c: c["id"])
        if args.phase == "development":
            configs = [
                c for c in configs if all(by_paper[p]["split"] == "development" for p in reporting[c["id"]])
            ]
            # Deterministic structural development sample, selected before any inference.
            # Prioritize resolvable named identities, then preserve generic/unknown cases.
            configs.sort(
                key=lambda c: (
                    identity(c, by_method[c["method_id"]], reporting[c["id"]], papers)["own_title_paper_id"]
                    is None,
                    c["id"],
                )
            )
            named = [
                c
                for c in configs
                if identity(c, by_method[c["method_id"]], reporting[c["id"]], papers)["own_title_paper_id"]
                is not None
            ]
            other = [c for c in configs if c not in named]
            named_count = min(len(named), 2 * args.limit // 3)
            configs = (named[:named_count] + other[: args.limit - named_count])[: args.limit]
        allowed = (
            {p["paper_id"] for p in papers if p["split"] == "development"}
            if args.phase == "development"
            else None
        )
        for record in with_vector.records:
            if record["source_sha256"] != by_paper[record["paper_id"]]["sha256"]:
                raise ValueError("Text/source PDF hash binding mismatch")
        provider = Voyager(timeout=120)
        try:
            query, embedded = provider.embed([RETRIEVAL_TEXT], model=with_vector.manifest["model"])
        finally:
            provider.close()
        root = Path("data/cache/configuration-links") / digest(expected)[:16] / args.phase
        root.mkdir(parents=True, exist_ok=True)
        outputs = []

        def work(configuration):
            subject = identity(
                configuration, by_method[configuration["method_id"]], reporting[configuration["id"]], papers
            )
            key = digest(
                {
                    "binding": expected,
                    "subject": subject,
                    "allowed_papers": sorted(allowed) if allowed else None,
                }
            )
            cached = root / (key + ".json")
            if cached.exists():
                result = json.loads(cached.read_text())
                if result["binding"] != expected or result["subject"] != subject:
                    raise ValueError("Configuration-link staged binding mismatch")
                return dict(result, stage_replayed=True)
            evidence, retrieval = select_evidence(subject, with_vector, query[0], allowed)
            api = Voyager(timeout=120)
            try:
                answer = classify(subject, evidence, api)
            except (ValueError, RuntimeError) as error:
                # Durable failures remain unknown, not unsupported negative decisions.
                answer = {
                    "decision": "unknown",
                    "raw_decision": None,
                    "inference": None,
                    "reason": str(error),
                    "validation_warnings": ["inference_or_validation_failure"],
                    "source_links": [],
                    "quote_matches_source": False,
                }
            finally:
                api.close()
            result = {
                "binding": expected,
                "subject": subject,
                "answer": answer,
                "retrieval": retrieval,
                "source_passages": source_input(evidence),
                "stage_replayed": False,
            }
            atomic_json(cached, result)
            return result

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, c) for c in configs]
            for future in as_completed(futures):
                outputs.append(future.result())
                print(
                    json.dumps(
                        {
                            "phase": args.phase,
                            "complete": len(outputs),
                            "total": len(configs),
                            "decisions": dict(Counter(o["answer"]["decision"] for o in outputs)),
                        }
                    ),
                    flush=True,
                )
        outputs.sort(key=lambda o: o["subject"]["configuration_id"])
        result = {
            "status": "complete",
            "binding": expected,
            "phase": args.phase,
            "policy": POLICY,
            "embedding": {k: embedded[k] for k in ("elapsed_ms", "replayed")},
            "decisions": dict(Counter(o["answer"]["decision"] for o in outputs)),
            "outputs": outputs,
            "qualification": "Automatic model interpretation with literal identity and quote checks. No independent human source-accuracy annotation. No QA/scoring files are read.",
        }
        target = Path("artifacts/configuration-links-" + args.phase + ".json")
        atomic_json(target, result)
        if args.phase == "publish":
            with ReadOnlyStore(descriptor["index"]) as store:
                entries = {}
                for output in outputs:
                    cfg = output["subject"]["configuration_id"]
                    raw = store.db[prefix("entity", "method_configuration") + segment(cfg)]
                    entries[cfg] = {
                        "decision": output["answer"]["decision"],
                        "configuration_sha256": hashlib.sha256(raw).hexdigest(),
                    }
                semantic_outputs = []
                for output in outputs:
                    answer = {k: v for k, v in output["answer"].items() if k != "inference"}
                    inference = output["answer"].get("inference") or {}
                    semantic_outputs.append(
                        {
                            "subject": output["subject"],
                            "answer": answer,
                            "model": inference.get("model"),
                            "request_sha256": inference.get("request_sha256"),
                            "source_passages": output["source_passages"],
                        }
                    )
                semantic_report = {"binding": expected, "policy": POLICY, "outputs": semantic_outputs}
                generation = digest({"entries": entries, "source_links": semantic_report})[:16]
                links_path = Path("data/cache/configuration-links/published") / (generation + ".json")
                links_path.parent.mkdir(parents=True, exist_ok=True)
                if links_path.exists() and json.loads(links_path.read_text()) != semantic_report:
                    raise ValueError("Immutable source-link generation collision")
                atomic_json(links_path, semantic_report)
                policy_path = Path("data/cache/predicates") / ("automatic-" + generation + ".json")
                payload = {
                    "generation": generation,
                    "predicate_id": PREDICATE,
                    "provenance": result["qualification"],
                    "entries": entries,
                    "source_links_sha256": sha(links_path),
                    "source_binding": expected,
                }
                if policy_path.exists() and json.loads(policy_path.read_text()) != payload:
                    raise ValueError("Immutable predicate generation collision")
                policy_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(policy_path, payload)
                atomic_json(
                    Path("artifacts/semantic-predicates-automatic.json"),
                    {
                        "generation": generation,
                        "path": str(policy_path),
                        "manifest_sha256": sha(policy_path),
                        "source_links": str(links_path),
                        "source_links_sha256": sha(links_path),
                        "corpus_generation": json.loads(store.db[b"meta/manifest"])["sha256"],
                        "decisions": result["decisions"],
                        "binding": expected,
                    },
                )
    finally:
        with_vector.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["development", "publish"])
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--workers", type=int, default=2, choices=[1, 2])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
