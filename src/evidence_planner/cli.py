"""Local command line interface. No secrets are accepted as command arguments."""

import argparse
import json
from pathlib import Path
from time import perf_counter


def runtime_planner(*args, **kwargs):
    """Legacy commands load their implementation only when explicitly invoked."""
    from .server import runtime_planner as legacy_planner

    return legacy_planner(*args, **kwargs)


def read_json(value):
    if value.lstrip().startswith(("{", "[")):
        return json.loads(value)
    return json.loads(Path(value).read_text())


def main():
    parser = argparse.ArgumentParser(prog="evidence")
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve", help="Serve the local live planner API/explorer")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--legacy", action="store_true", help="Explicitly serve the previous generation and UI")
    server.add_argument("--warm-ann", action="store_true", help="Preload ANN indexes and report startup time")
    server.add_argument("--descriptor", help="Explicit revamp generation descriptor, including labeled mocks")
    build = commands.add_parser(
        "build-pilot", help="Build an immutable RocksDB generation from source-audited fixture"
    )
    build.add_argument("--db", default="data/indexes/pilot-v2")
    for name in ("query", "explain"):
        command = commands.add_parser(name, help="Legacy numerical experiment; use ask for the active engine")
        command.add_argument("query", help="Query JSON object or path to a JSON file")
        command.add_argument("--db", default="data/indexes/pilot-v2")
        command.add_argument(
            "--cost-model", help="Explicit numerical cost override; defaults to the verified runtime model"
        )
        if name == "query":
            command.add_argument(
                "--plan", choices=["auto", "P01", "P02", "P03", "P04", "P11", "P12"], default="auto"
            )
    for name in ("materialize", "cache"):
        command = commands.add_parser(name, help="Populate a versioned summary or complete query cache")
        command.add_argument("query")
        command.add_argument("--db", default="data/indexes/pilot-v2")
    hybrid = commands.add_parser(
        "hybrid", help="Legacy numerical/semantic predicate experiment"
    )
    hybrid.add_argument("query", help="HybridQuery JSON or file")
    hybrid.add_argument("--db", default="data/indexes/pilot-v2")
    hybrid.add_argument(
        "--policy", help="Frozen predicate manifest; defaults to the live-source pilot policy"
    )
    extract = commands.add_parser(
        "extract", help="Automatically parse one PDF with Docling and crop its regions"
    )
    extract.add_argument("pdf")
    extract.add_argument("--ocr", action="store_true")
    for name in ("search", "ask"):
        command = commands.add_parser(
            name, help="Legacy text-search baseline" if name == "search" else "Ask the active evidence engine in natural language"
        )
        command.add_argument("question")
        command.add_argument("--index")
        command.add_argument("--paper")
        command.add_argument("-k", type=int, default=5)
        if name == 'ask':
            command.add_argument('--legacy', action='store_true', help='Use the historical text-only RAG baseline')
            command.add_argument('--descriptor', help='Explicit evidence generation, including labeled mocks')
            command.add_argument('--json', dest='json_output', action='store_true', help='Print the complete answer and execution trace')
        if name == "search":
            command.add_argument("--plan", choices=["auto", "P05", "P06", "P07", "P08"], default="auto")
            command.add_argument("--approximate", action="store_true")
            command.add_argument("--minimum-mean-recall", type=float)
    translate = commands.add_parser(
        "translate", help="Legacy natural-language translation experiment"
    )
    translate.add_argument("question")
    translate.add_argument("--db", default="data/indexes/pilot-v2")
    args = parser.parse_args()
    if args.command == "serve":
        if args.legacy:
            if args.descriptor:
                raise ValueError("--descriptor selects a revamp generation; use it without --legacy")
            from .server import serve

            serve(args.port, warm_ann=args.warm_ann, legacy=True)
        else:
            from .revamp.grounded_runtime import serve_evidence

            if args.warm_ann:
                raise ValueError("--warm-ann applies to --legacy; the pilot uses exact vector access")
            if args.descriptor:
                serve_evidence(args.port, descriptor_path=args.descriptor)
            else:
                serve_evidence(args.port)
        return
    if args.command == 'ask' and not args.legacy:
        if args.index or args.paper or args.k != 5:
            parser.error('--index, --paper and -k belong to ask --legacy; the active engine resolves scope from the question')
        if not args.question.strip() or len(args.question) > 4000:
            parser.error('Provide a question of 1–4000 characters')
        from .revamp.grounded_runtime import EvidenceAPI

        api = EvidenceAPI(Path.cwd(), **({'descriptor_path': args.descriptor} if args.descriptor else {}))
        try:
            result = api.run({'question': args.question, 'synthesize': True})
        finally:
            api.close()
        if args.json_output:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif result.get('status') != 'ok':
            print(result.get('message') or 'The requested evidence could not be resolved.')
        else:
            answer = result.get('answer') or {}
            sentences = answer.get('sentences', [])
            print('\n'.join(s['text'] for s in sentences) if sentences else 'Answer withheld; inspect the source evidence in the dashboard or use --json.')
            for limitation in answer.get('limitations', []):
                print(limitation)
            for coverage in result.get('resolution', {}).get('source_list_coverage', []):
                if coverage['unmatched_keys']:
                    print('No exact result-table match for source names: ' + ', '.join(coverage['unmatched_keys']) + '.')
            print('Plan: ' + result['selected'])
        return
    if args.command == 'ask' and args.descriptor:
        parser.error('--descriptor selects the active engine; omit --legacy')
    from .datasets import pilot
    from .executor import execute
    from .models import Query
    from .planner import CostModel
    from .storage import Store
    if args.command == "build-pilot":
        rows, entities = pilot()
        Store.build(args.db, rows, entities)
        result = {
            "db": args.db,
            "observations": len(rows),
            "source": "Codex-audited development fixture; automatic ingestion separate",
        }
    elif args.command == "extract":
        from .ingestion import extract

        result = extract(args.pdf, ocr=args.ocr)
    elif args.command in ("cache", "materialize"):
        from .reuse import materialize, populate_cache

        q = Query.model_validate(read_json(args.query))
        with Store(args.db) as store:
            population_start = perf_counter()
            if args.command == "materialize":
                result = materialize(store, q)
            else:
                execution = execute(store, q, "P04")
                populate_cache(store, q, execution)
                result = {"populated": True, "population": execution.model_dump()}
            result["population_wall_ms"] = (perf_counter() - population_start) * 1000
    elif args.command in ("query", "explain"):
        from .analytical_access import execute_analytical
        from .analytical_contracts import AnalyticalQuery
        from .analytical_planner import AnalyticalPlanner
        from .readonly_store import ReadOnlyStore

        payload = read_json(args.query)
        analytical = payload.get("operation") in ("range", "difference") or payload.get("bounds") is not None
        q = (AnalyticalQuery if analytical else Query).model_validate(payload)
        planner = runtime_planner(Path.cwd())
        if args.cost_model:
            from .planner import FEATURES

            weights = read_json(args.cost_model)["weights_ms"]
            planner.numerical = CostModel([weights[f] for f in FEATURES])
            planner.calibration_provenance["numerical_hybrid"] = "explicit_numerical_cost_override"
            planner.calibration_provenance["numerical_cost_override"] = str(Path(args.cost_model))
            planner.calibration_provenance["qualification"] = (
                "Explicit numerical coefficients override the evaluated selection model; published planner performance does not apply to this override. Other operator models retain their named provenance."
            )
        if planner.numerical is None:
            raise ValueError("Build a calibrated numerical model or supply --cost-model")
        with ReadOnlyStore(args.db) as store:
            extension = AnalyticalPlanner.from_artifacts(Path.cwd(), {"query": store}) if analytical else None
            result = extension.choose(store, q) if extension else planner.explain(q, store=store)
            result["planner_calibration"] = (
                extension.provenance if extension else planner.calibration_provenance
            )
            if args.command == "query":
                plan = result["selected"] if args.plan == "auto" else args.plan
                result["execution"] = (
                    execute_analytical(store, q, plan) if analytical else execute(store, q, plan).model_dump()
                )
                result["evidence"] = [
                    json.loads(store.get(oid))
                    for oid in (result["execution"]["ids"] or result["execution"].get("witness_ids", []))
                ]
    elif args.command == "translate":
        from .language import translate

        with Store(args.db) as store:
            result = translate(args.question, store)
    elif args.command == "hybrid":
        from .hybrid import HybridQuery, PredicateTable

        query = HybridQuery.model_validate(read_json(args.query))
        policy_path = args.policy
        if policy_path is None:
            generation = read_json("artifacts/semantic-predicates-pilot.json")["generation"]
            policy_path = f"data/cache/predicates/pilot-{generation}.json"
        policy = PredicateTable(policy_path)
        with Store(args.db) as store:
            policy.attach(store)
            planner = runtime_planner(Path.cwd())
            result = planner.run(query, store=store, predicates=policy)
            result["planner_calibration"] = planner.calibration_provenance
    else:
        from .language import rag_answer
        from .provider import Voyager
        from .vectors import VectorStore

        corpus_report = (
            "artifacts/semantic-corpus.json"
            if Path("artifacts/semantic-corpus.json").exists()
            else "artifacts/semantic-pilot.json"
        )
        index = args.index or read_json(corpus_report)["index"]
        vectors = VectorStore(index)
        api = Voyager()
        try:
            started = perf_counter()
            vector, metadata = api.embed([args.question], model=vectors.manifest["model"])
            embedding_client_ms = (perf_counter() - started) * 1000
            eligible = [r["id"] for r in vectors.records if args.paper is None or r["paper_id"] == args.paper]
            if getattr(args, "plan", "P05") == "auto":
                from .engine import SemanticQuery

                query = SemanticQuery(
                    filters={"paper_id": args.paper} if args.paper else {},
                    k=args.k,
                    mode="approximate" if args.approximate else "exact",
                    minimum_mean_recall=args.minimum_mean_recall,
                )
                planner = runtime_planner(Path.cwd(), vectors.manifest)
                run = planner.run(
                    query, vector=vector[0], vectors=vectors, query_model=vectors.manifest["model"]
                )
                result = dict(
                    run["execution"], explain=run["explain"], planner_and_execution_ms=run["elapsed_ms"]
                )
                result["planner_calibration"] = planner.calibration_provenance
            else:
                result = vectors.search(
                    vector[0],
                    eligible=eligible,
                    k=args.k,
                    plan=getattr(args, "plan", "P05"),
                    mode="approximate" if getattr(args, "approximate", False) else "exact",
                )
            result["embedding_original_request_ms"] = metadata["elapsed_ms"]
            result["embedding_client_ms"] = embedding_client_ms
            result["embedding_replayed"] = metadata["replayed"]
            evidence = [vectors.record(h["id"]) for h in result["hits"]]
            result["evidence"] = evidence
            if args.command == "ask":
                result["answer"] = rag_answer(args.question, evidence, api)
            result["end_to_end_ms"] = (perf_counter() - started) * 1000
        finally:
            api.close()
            vectors.close()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
