import argparse
import json

from evidence_planner.revamp.bar_publication import publish

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publish staged native bar relationships without changing previous generations")
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--activate", action="store_true")
    args = parser.parse_args()
    print(json.dumps(publish(embed=args.embed, activate=args.activate)), flush=True)
