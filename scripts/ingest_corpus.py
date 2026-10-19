"""Automate corpus preparation, source-checked ingestion, publication, QA and evaluation."""

import argparse
import json

from evidence_planner.revamp.corpus_ingestion import ingest, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "ingest", "publish", "qa", "evaluate", "all"])
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    if args.phase in {"prepare", "all"}:
        result = prepare()
        print(json.dumps({k: result[k] for k in ("status", "target_papers", "retained_base_papers", "new_regions", "source_errors")}))
    if args.phase in {"ingest", "all"}:
        ingest(args.workers, args.limit)
    if args.phase in {"publish", "all"}:
        from evidence_planner.revamp.corpus_publication import publish
        publish(activate=args.activate)
    if args.phase in {"qa", "all"}:
        from evidence_planner.revamp.corpus_qa import generate
        generate()
    if args.phase in {"evaluate", "all"}:
        from evidence_planner.revamp.corpus_evaluation import evaluate
        evaluate()


if __name__ == "__main__":
    main()
