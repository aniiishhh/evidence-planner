"""Automate corpus preparation, source-checked ingestion, publication, QA and evaluation."""

import argparse
import fcntl
import json
from time import time

from evidence_planner.revamp.corpus_ingestion import OUT, ingest, prepare
from evidence_planner.text_indexing import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "ingest", "publish", "qa", "evaluate", "all"])
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another corpus pipeline is already running") from None
        phases = ["prepare", "ingest", "publish", "qa", "evaluate"] if args.phase == "all" else [args.phase]
        ledger = {"requested": args.phase, "activate": args.activate, "started_unix": time(), "steps": []}
        for phase in phases:
            started = time()
            ledger.update(status="running", phase=phase)
            atomic_json(OUT / "pipeline.json", ledger)
            try:
                if phase == "prepare":
                    result = prepare()
                    print(json.dumps({k: result[k] for k in ("status", "target_papers", "retained_base_papers", "new_regions", "source_errors")}))
                elif phase == "ingest":
                    result = ingest(args.workers, args.limit)
                    if args.phase == "all" and result["status"] != "staged":
                        raise RuntimeError("Ingestion incomplete; saved results retained. Resume before publication")
                elif phase == "publish":
                    from evidence_planner.revamp.corpus_publication import publish
                    publish(activate=args.activate)
                elif phase == "qa":
                    from evidence_planner.revamp.corpus_qa import generate
                    from evidence_planner.revamp.corpus_qa_completion import complete
                    from evidence_planner.revamp.corpus_qa_revision import improve
                    generate()
                    improve()
                    complete()
                else:
                    from evidence_planner.revamp.corpus_evaluation import evaluate
                    evaluate()
            except Exception as error:
                ledger.update(status="failed", error_type=type(error).__name__, error=str(error)[:400])
                atomic_json(OUT / "pipeline.json", ledger)
                raise
            ledger["steps"].append({"phase": phase, "status": "complete", "seconds": round(time()-started, 2)})
        ledger.update(status="complete", seconds=round(time()-ledger["started_unix"], 2))
        atomic_json(OUT / "pipeline.json", ledger)


if __name__ == "__main__":
    main()
