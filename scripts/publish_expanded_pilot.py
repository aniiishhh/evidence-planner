"""Publish/optionally activate the completed 15-paper staging generation."""

import argparse
import json

from evidence_planner.revamp.expanded_publication import publish

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embed", action="store_true")
    p.add_argument("--activate", action="store_true")
    p.add_argument("--source", default="data/revamp/full-pilot-v2")
    a = p.parse_args()
    print(
        json.dumps(publish(allow_embeddings=a.embed, activate=a.activate, source_base=a.source)), flush=True
    )
