"""Link a bounded set of main result tables selected by captions, without fixture input."""

import json
import re
from pathlib import Path

from evidence_planner.table_linking import link_table


def main():
    reports = []
    for extraction in json.loads(Path("artifacts/extraction-pilot.json").read_text()):
        path = Path(extraction["output"]) / "document.json"
        raw = json.loads(path.read_text())
        # First two caption-matched result tables per paper, deliberately development-only.
        eligible = []
        for i, table in enumerate(raw["tables"]):
            caption = " ".join(
                raw["texts"][int(c["$ref"].split("/")[-1])]["text"]
                for c in table.get("captions", [])
                if c["$ref"].startswith("#/texts/")
            )
            if re.search(r"success rates?|evaluation of Agent-E", caption, re.I):
                eligible.append(i)
        for i in eligible[:2]:
            print(f"Linking {path.parent.parent.name} table {i}", flush=True)
            try:
                report = link_table(path, i)
                reports.append(report)
                print(
                    json.dumps(
                        {
                            "table": i,
                            "claims": len(report["checked_claims"]),
                            "issues": report["interpretation"]["issues"],
                        }
                    ),
                    flush=True,
                )
            except (ValueError, RuntimeError) as e:
                reports.append({"source_document": str(path), "table_index": i, "error": str(e)})
            Path("artifacts/table-linking-pilot.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
