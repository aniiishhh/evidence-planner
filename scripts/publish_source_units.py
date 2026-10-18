"""Normalize all published tables and optionally publish/activate the corrected generation."""

import argparse
import json

from evidence_planner.revamp.unit_publication import publish, stage

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    report = stage()
    print(json.dumps(report["counts"]), flush=True)
    if args.publish:
        print(json.dumps(publish(embed=args.embed, activate=args.activate)), flush=True)
