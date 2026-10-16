"""Freeze reuse requests from existing independent query splits, without timing selection."""

import hashlib
import json
from pathlib import Path

from evidence_planner.storage import dumps
from evidence_planner.text_indexing import atomic_json

ROOT = Path("artifacts/evaluation/reuse-v1")
PROTOCOL = Path("docs/evaluation/reuse-protocol-v1.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if dumps(json.loads(path.read_text())) != dumps(value):
            raise ValueError("Frozen reuse workload differs; version the study")
    else:
        atomic_json(path, value)


def main():
    protocol = json.loads(PROTOCOL.read_text())
    ROOT.mkdir(parents=True, exist_ok=True)
    bound = {"protocol_sha256": sha(PROTOCOL), "strata": []}
    numeric = json.loads(Path("docs/evaluation/planner-protocol-v1.json").read_text())
    for role in protocol["roles"]:
        for track in protocol["tracks"]:
            for size in protocol["sizes"]:
                path = Path(protocol["input_workloads"].format(role=role, track=track, size=size))
                original = json.loads(path.read_text())
                template = "cal-rank-modality" if role == "calibration" else "eval-rank-modality-agent"
                allowed_k = numeric[f"{role}_k"][:2]
                requests = [
                    r
                    for r in original["requests"]
                    if r["family"] == "numerical"
                    and (
                        r["query"]["operation"] == "aggregate"
                        or (
                            r["template"] == template
                            and r["query"]["direction"] == "higher"
                            and r["query"]["k"] in allowed_k
                        )
                    )
                ]
                groups = {}
                for r in requests:
                    groups.setdefault(r["query"]["comparison_scope"], []).append(r)
                if any(len(rs) != 7 for rs in groups.values()):
                    raise ValueError("Expected five aggregates and two rankings per selected scope")
                if sha(original["dataset"]) != original["dataset_sha256"]:
                    raise ValueError("Frozen source dataset changed")
                bound["strata"].append(
                    {
                        "role": role,
                        "track": track,
                        "size": size,
                        "input_workload": str(path),
                        "input_workload_sha256": sha(path),
                        "dataset": original["dataset"],
                        "dataset_sha256": original["dataset_sha256"],
                        "index": f"data/indexes/reuse-v1-{role}-{track}-{size}",
                        "groups": {s: sorted(rs, key=lambda r: r["id"]) for s, rs in sorted(groups.items())},
                    }
                )
    immutable(ROOT / "workloads.json", bound)
    immutable("docs/evaluation/reuse-workloads-v1.json", bound)
    print(
        json.dumps(
            {
                "strata": len(bound["strata"]),
                "requests_by_split": {
                    role: sum(
                        sum(map(len, s["groups"].values())) for s in bound["strata"] if s["role"] == role
                    )
                    for role in protocol["roles"]
                },
            }
        )
    )


if __name__ == "__main__":
    main()
