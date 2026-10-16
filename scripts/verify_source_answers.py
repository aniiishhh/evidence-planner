"""Verify the separate source-QA answer reference publication."""

import json
from pathlib import Path

from evidence_planner.source_answers import verify_answer_bundle


def main():
    result = verify_answer_bundle(Path.cwd())
    Path("docs/results/source-answer-reference-validation-v1.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
