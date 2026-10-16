"""Verify source-linked automatic predicate generations before serving them."""

import hashlib
import json
from pathlib import Path

from .hybrid import PredicateTable
from .method_links import POLICY, PREDICATE, digest, validate_decision


def verified_method_policy(root, store, vector_manifest):
    root = Path(root).resolve()
    descriptor_path = root / "artifacts/semantic-predicates-automatic.json"
    if not descriptor_path.exists():
        return None, {}
    descriptor = json.loads(descriptor_path.read_text())
    if json.loads(store.db[b"meta/manifest"])["sha256"] != descriptor["corpus_generation"]:
        raise ValueError("Automatic semantic policy belongs to another numerical generation")
    if not vector_manifest or vector_manifest["sha256"] != descriptor["binding"]["vector_generation"]:
        raise ValueError("Automatic semantic policy belongs to another text generation")

    def read_bound(path, expected):
        path = (root / path).resolve()
        if not path.is_relative_to(root / "data/cache"):
            raise ValueError("Invalid automatic semantic artifact location")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Automatic semantic source/manifest hash changed")
        return json.loads(raw)

    manifest = read_bound(descriptor["path"], descriptor["manifest_sha256"])
    report = read_bound(descriptor["source_links"], descriptor["source_links_sha256"])
    if (
        manifest["generation"] != descriptor["generation"]
        or manifest["predicate_id"] != PREDICATE
        or manifest["source_binding"] != descriptor["binding"]
        or manifest["source_links_sha256"] != descriptor["source_links_sha256"]
        or report["binding"] != descriptor["binding"]
        or report["policy"] != POLICY
        or report["binding"]["policy_sha256"] != digest(POLICY)
    ):
        raise ValueError("Automatic semantic policy/source binding disagrees")
    if set(descriptor["binding"]["implementation"]) != {"method_links.py", "link_configuration_text.py"}:
        raise ValueError("Automatic semantic implementation binding is incomplete")
    for name, expected in descriptor["binding"]["implementation"].items():
        path = root / ("scripts" if name == "link_configuration_text.py" else "src/evidence_planner") / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Automatic semantic implementation changed after source-policy freeze")
    links = {}
    for row in report["outputs"]:
        cfg, answer = row["subject"]["configuration_id"], row["answer"]
        if cfg in links or manifest["entries"][cfg]["decision"] != answer["decision"]:
            raise ValueError("Automatic semantic manifest/source decisions disagree")
        if answer["decision"] != "unknown":
            revalidated = validate_decision(
                row["subject"],
                row["source_passages"],
                {
                    k: answer[k]
                    for k in (
                        "decision",
                        "attribution",
                        "source_id",
                        "quote",
                        "attribution_source_id",
                        "attribution_quote",
                        "variant_supported",
                        "reason",
                    )
                },
            )
            if revalidated["decision"] != answer["decision"]:
                raise ValueError("Automatic semantic literal identity/quote checks no longer pass")
        links[cfg] = row
    if set(links) != set(manifest["entries"]):
        raise ValueError("Automatic semantic source decisions are incomplete")
    return PredicateTable(root / descriptor["path"]), links
