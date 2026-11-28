"""Compare the production extraction check with an accepted-status control."""

import json
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    fixture = run_path(str(ROOT / "tests/test_revamp_native.py"))
    native_ops = fixture["native_ops"]
    step = fixture["step"]
    selection = fixture["Selection"]
    expected = {"count": "2", "sum": "12.50", "mean": "6.25"}
    outcomes = {}

    with TemporaryDirectory(prefix="evidence-coverage-") as workdir:
        open_fixture = contextmanager(fixture["api"].__wrapped__)
        with open_fixture(Path(workdir)) as api:
            for status in ("partial", "source_checked"):
                api.native.extraction["z"] = {
                    "status": status,
                    "errors": ["unresolved_source_cells"] if status == "partial" else [],
                }
                results = {}
                for operation, value in expected.items():
                    try:
                        result = native_ops.execute(api, step(operation=operation), "N_POST")
                    except ValueError as error:
                        assert status == "partial" and "incompletely extracted" in str(error)
                        results[operation] = "blocked"
                    else:
                        observed = result["analytical"]["groups"][0]["value"]
                        assert status == "source_checked" and Decimal(observed) == Decimal(value)
                        results[operation] = observed

                lookup = step(selections=[selection(column="c0", rows=["r0"])])
                result = native_ops.execute(api, lookup, "N_POST")
                results["lookup"] = result["measurements"][0]["value"]
                assert results["lookup"] == "2.50"
                outcomes[status] = results

    print(json.dumps(outcomes, indent=2))


if __name__ == "__main__":
    main()
