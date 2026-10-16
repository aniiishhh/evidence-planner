import hashlib
import json
from pathlib import Path

import pytest

from evidence_planner.datasets import synthetic
from evidence_planner.method_links import POLICY, PREDICATE, digest, identity
from evidence_planner.method_policy_runtime import verified_method_policy
from evidence_planner.storage import Store, prefix, segment


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_runtime_revalidates_binding_identity_quotes_and_configuration(tmp_path):
    rows, entities = synthetic(seed=151, n=1000)
    Store.build(tmp_path / "db", rows, entities)
    cfg = entities["method_configuration"][0]["id"]
    subject = identity(
        {"id": cfg}, {"name": "Agent-B"}, {"reporter"}, [{"paper_id": "origin", "title": "Agent-B: Method"}]
    )
    record = {
        "id": "source",
        "paper_id": "origin",
        "source_sha256": "pinned-pdf-hash",
        "content": "Agent-B delegates tasks from a planner to a separate executor.",
    }
    answer = {
        "decision": "true",
        "attribution": "named_subject",
        "source_id": "source",
        "quote": record["content"],
        "attribution_source_id": None,
        "attribution_quote": None,
        "variant_supported": True,
        "reason": "Separate controller.",
        "source_links": [],
    }
    code = {
        "method_links.py": "src/evidence_planner/method_links.py",
        "link_configuration_text.py": "scripts/link_configuration_text.py",
    }
    hashes = {}
    for name, original in code.items():
        target = tmp_path / original
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(original).read_bytes())
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    binding = {"policy_sha256": digest(POLICY), "vector_generation": "vectors", "implementation": hashes}
    report = {
        "binding": binding,
        "policy": POLICY,
        "outputs": [{"subject": subject, "answer": answer, "source_passages": [record]}],
    }
    links_path = tmp_path / "data/cache/links.json"
    links_sha = write(links_path, report)
    with Store(tmp_path / "db") as store:
        manifest = {
            "generation": "generation",
            "predicate_id": PREDICATE,
            "source_binding": binding,
            "source_links_sha256": links_sha,
            "provenance": "Unit fixture, not a source-accuracy claim.",
            "entries": {
                cfg: {
                    "decision": "true",
                    "configuration_sha256": hashlib.sha256(
                        store.db[prefix("entity", "method_configuration") + segment(cfg)]
                    ).hexdigest(),
                }
            },
        }
        policy_path = tmp_path / "data/cache/policy.json"
        descriptor = {
            "path": "data/cache/policy.json",
            "manifest_sha256": write(policy_path, manifest),
            "generation": "generation",
            "source_links": "data/cache/links.json",
            "source_links_sha256": links_sha,
            "binding": binding,
            "corpus_generation": json.loads(store.db[b"meta/manifest"])["sha256"],
        }
        descriptor_path = tmp_path / "artifacts/semantic-predicates-automatic.json"
        write(descriptor_path, descriptor)
        policy, links = verified_method_policy(tmp_path, store, {"sha256": "vectors"})
        assert links[cfg]["answer"]["decision"] == "true"
        policy.attach(store)
        from evidence_planner.planner import CostModel
        from evidence_planner.server import ExperimentAPI

        api = ExperimentAPI({"automatic": store}, CostModel([0.1] * 7), tmp_path, method_links=links)
        shown = api.run(
            {
                "dataset": "automatic",
                "query": {
                    "comparison_scope": "mock-0",
                    "metric_id": "success",
                    "filters": {"configuration_id": cfg},
                    "k": 3,
                },
            }
        )
        assert shown["evidence"]
        assert all(item["method_link"]["quote"] == record["content"] for item in shown["evidence"])
        assert all(item["method_link"]["decision"] == "true" for item in shown["evidence"])
        with pytest.raises(ValueError, match="text generation"):
            verified_method_policy(tmp_path, store, {"sha256": "other"})
        links_path.write_text("changed")
        with pytest.raises(ValueError, match="hash changed"):
            verified_method_policy(tmp_path, store, {"sha256": "vectors"})
        # Matching file hashes cannot turn a different subject into valid evidence.
        report["outputs"][0]["answer"]["quote"] = "Invented statement."
        descriptor["source_links_sha256"] = write(links_path, report)
        manifest["source_links_sha256"] = descriptor["source_links_sha256"]
        descriptor["manifest_sha256"] = write(policy_path, manifest)
        write(descriptor_path, descriptor)
        with pytest.raises(ValueError, match="quote checks"):
            verified_method_policy(tmp_path, store, {"sha256": "vectors"})
