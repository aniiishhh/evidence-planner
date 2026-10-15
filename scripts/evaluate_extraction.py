"""Uncorrected Docling discovery audit. Does not call token matches claim accuracy."""

import json
from decimal import Decimal
from pathlib import Path


def main():
    fixture = json.loads(Path("data/pilot/fixture.json").read_text())["tables"]
    evidence = {r["id"]: r for r in fixture["evidence"]}
    manifests = json.loads(Path("artifacts/extraction-pilot.json").read_text())
    candidates = {}
    for m in manifests:
        paper = Path(m["output"]).parent.name
        candidates[paper] = json.loads((Path(m["output"]) / "numeric-candidates.json").read_text())
    results = []
    for claim in fixture["observation"]:
        ev = evidence[claim["evidence_id"]]
        matches = []
        for c in candidates[ev["paper_id"]]:
            if ev["page"] in [p["page_no"] for p in c["provenance"]] and Decimal(c["raw_value"]) == Decimal(
                claim["raw_value"]
            ):
                matches.append(
                    {
                        "table": c["table_index"],
                        "row": c["cell"]["start_row_offset_idx"],
                        "column": c["cell"]["start_col_offset_idx"],
                        "text": c["cell"]["text"],
                    }
                )
        results.append(
            {
                "id": claim["id"],
                "evidence_type": ev["evidence_type"],
                "status": "numeric_token_found_on_source_page"
                if matches
                else "numeric_token_not_found_in_table_candidates",
                "matches": matches,
            }
        )
    report = {
        "observations": len(results),
        "token_found": sum(bool(r["matches"]) for r in results),
        "qualification": "Discovery diagnostic only: equal numerical tokens on the right page do not verify row/column/metric/configuration linking. "
        "Prose observations are outside table detection. No fixture values fed into extraction/repair.",
        "results": results,
    }
    Path("artifacts/extraction-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
