"""Local command line interface. No secrets are accepted as command arguments."""

import argparse
import json
from pathlib import Path

from .datasets import pilot
from .executor import execute
from .models import Query
from .planner import CostModel, choose
from .storage import Store


def read_json(value):
    if value.lstrip().startswith(("{", "[")):
        return json.loads(value)
    return json.loads(Path(value).read_text())


def main():
    parser = argparse.ArgumentParser(prog="evidence")
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve", help="Serve the local live planner API/explorer")
    server.add_argument("--port", type=int, default=8765)
    build = commands.add_parser(
        "build-pilot", help="Build an immutable RocksDB generation from source-audited fixture"
    )
    build.add_argument("--db", default="data/indexes/pilot-v1")
    for name in ("query", "explain"):
        command = commands.add_parser(name)
        command.add_argument("query", help="Query JSON object or path to a JSON file")
        command.add_argument("--db", default="data/indexes/pilot-v1")
        command.add_argument("--cost-model", default="artifacts/planner/cost-model.json")
        if name == "query":
            command.add_argument(
                "--plan", choices=["auto", "P01", "P02", "P03", "P04", "P11", "P12"], default="auto"
            )
    for name in ("materialize", "cache"):
        command = commands.add_parser(name, help="Populate a versioned summary or complete query cache")
        command.add_argument("query")
        command.add_argument("--db", default="data/indexes/pilot-v1")
    extract = commands.add_parser(
        "extract", help="Automatically parse one PDF with Docling and crop its regions"
    )
    extract.add_argument("pdf")
    extract.add_argument("--ocr", action="store_true")
    for name in ("search", "ask"):
        command = commands.add_parser(
            name, help="Search actual paper text" if name == "search" else "Text-only RAG baseline"
        )
        command.add_argument("question")
        command.add_argument("--index")
        command.add_argument("--paper")
        command.add_argument("-k", type=int, default=5)
        if name == "search":
            command.add_argument("--plan", choices=["P05", "P06", "P07", "P08"], default="P05")
            command.add_argument("--approximate", action="store_true")
    translate = commands.add_parser(
        "translate", help="Translate a natural-language request into a validated query contract"
    )
    translate.add_argument("question")
    translate.add_argument("--db", default="data/indexes/pilot-v1")
    args = parser.parse_args()
    if args.command == "serve":
        from .server import serve

        serve(args.port)
        return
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
            if args.command == "materialize":
                result = materialize(store, q)
            else:
                execution = execute(store, q, "P04")
                populate_cache(store, q, execution)
                result = {"populated": True, "population": execution.model_dump()}
    elif args.command in ("query", "explain"):
        q = Query.model_validate(read_json(args.query))
        weights = read_json(args.cost_model)["weights_ms"]
        from .planner import FEATURES

        model = CostModel([weights[f] for f in FEATURES])
        with Store(args.db) as store:
            result = choose(store, q, model)
            if args.command == "query":
                plan = result["selected"] if args.plan == "auto" else args.plan
                execution = execute(store, q, plan)
                result["execution"] = execution.model_dump()
                result["evidence"] = [json.loads(store.get(oid)) for oid in execution.ids]
                result["calibration_note"] = (
                    "Current local coefficients fitted on controlled mock data; real-corpus calibration remains separate."
                )
    elif args.command == "translate":
        from .language import translate

        with Store(args.db) as store:
            result = translate(args.question, store)
    else:
        from .language import rag_answer
        from .provider import Voyager
        from .vectors import VectorStore

        index = args.index or read_json("artifacts/semantic-pilot.json")["index"]
        vectors = VectorStore(index)
        api = Voyager()
        try:
            vector, metadata = api.embed([args.question], model=vectors.manifest["model"])
            eligible = [r["id"] for r in vectors.records if args.paper is None or r["paper_id"] == args.paper]
            result = vectors.search(
                vector[0],
                eligible=eligible,
                k=args.k,
                plan=getattr(args, "plan", "P05"),
                mode="approximate" if getattr(args, "approximate", False) else "exact",
            )
            result["embedding_ms"] = metadata["elapsed_ms"]
            result["embedding_replayed"] = metadata["replayed"]
            evidence = [vectors.records[vectors.positions[h["id"]]] for h in result["hits"]]
            result["evidence"] = evidence
            if args.command == "ask":
                result["answer"] = rag_answer(args.question, evidence, api)
        finally:
            api.close()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
