"""Validate the scoring-only source-reference bundle and save a reproducible summary."""

import json
from pathlib import Path

from evidence_planner.source_references import verify_bundle


def main():
    result = verify_bundle(Path.cwd())
    output = Path("docs/results/source-reference-validation-v1.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
