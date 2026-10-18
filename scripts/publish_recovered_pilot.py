"""Publish/optionally activate the completed 15-paper staging generation."""

import argparse
import json

from evidence_planner.revamp.recovered_publication import publish

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embed", action="store_true")
    p.add_argument("--activate", action="store_true")
    p.add_argument("--source", default="data/revamp/full-pilot-v4")
    p.add_argument(
        "--reuse", required=True, help="Immutable searchable descriptor used for exact-text vector reuse"
    )
    a = p.parse_args()
    print(
        json.dumps(
            publish(
                allow_embeddings=a.embed, activate=a.activate, source_base=a.source, reuse_descriptor=a.reuse
            )
        ),
        flush=True,
    )
