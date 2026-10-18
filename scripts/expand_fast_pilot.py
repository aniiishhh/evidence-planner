"""Resume the 15-paper pilot using the validated OpenRouter DeepSeek transport."""

import argparse

from evidence_planner.revamp.fast_expansion import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    run(workers=args.workers)
