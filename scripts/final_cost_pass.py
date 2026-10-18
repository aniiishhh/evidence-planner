"""One bounded pooled cost pass over the real pilot and mock scale extremes."""

import argparse

from evidence_planner.revamp.bounded_costs import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "descriptors",
        nargs="*",
        default=[
            "data/revamp/composite-units-v2/searchable.json",
            "data/revamp/mock-attributes-5101/1000/searchable.json",
            "data/revamp/mock-attributes-5101/50000/searchable.json",
        ],
    )
    run(p.parse_args().descriptors)
