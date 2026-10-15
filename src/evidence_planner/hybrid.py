"""Configuration semijoins: semantic-first versus numerical-order-first.

The decision table is an immutable predicate-policy generation. Its provenance
may be generator truth, a model response or a reviewed label; never conflate
those sources. Timed replay measures local DB work, not live model latency.
"""

import heapq
import json
from pathlib import Path
from time import perf_counter

from pydantic import model_validator

from .executor import ranking, select_posting
from .models import Contract, Query, Work
from .storage import dumps, prefix, segment


class HybridQuery(Contract):
    numerical: Query
    predicate_id: str
    policy_generation: str
    distinct_configurations: bool = True

    @model_validator(mode="after")
    def topk_only(self):
        if self.numerical.operation != "topk":
            raise ValueError("Hybrid ranking currently requires topk")
        return self


class PredicateTable:
    def __init__(self, path):
        raw = json.loads(Path(path).read_text())
        self.generation = raw["generation"]
        self.predicate_id = raw["predicate_id"]
        self.provenance = raw["provenance"]
        self.entries = raw["entries"]

    @classmethod
    def build(cls, store, path, *, predicate_id, generation, decisions, provenance):
        """Persist decisions with configuration content hashes, refusing stale text."""
        import hashlib

        from rocksdict import WriteBatch

        target = Path(path)
        if target.exists():
            raise FileExistsError("Predicate manifests are immutable")
        entries = {}
        batch = WriteBatch(raw_mode=True)
        for cfg, decision in decisions.items():
            if decision not in ("true", "false", "unknown"):
                raise ValueError("Semantic decisions must be true, false or unknown")
            raw = store.db[prefix("entity", "method_configuration") + segment(cfg)]
            digest = hashlib.sha256(raw).hexdigest()
            payload = {"decision": decision, "configuration_sha256": digest}
            entries[cfg] = payload
            key = prefix("predicate", generation, predicate_id) + segment(cfg)
            if store.db.get(key) is not None:
                raise FileExistsError("Predicate entries are immutable within a generation")
            batch[key] = dumps(payload)
        store.db.write(batch)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "generation": generation,
                    "predicate_id": predicate_id,
                    "provenance": provenance,
                    "entries": entries,
                },
                indent=2,
            )
            + "\n"
        )
        return cls(path)

    def verify(self, store, cfg, work):
        import hashlib

        work.semantic_decisions += 1
        work.join_rows += 1
        raw = store.db[prefix("entity", "method_configuration") + segment(cfg)]
        work.bytes_read += len(raw)
        entry = self.entries.get(cfg)
        if entry is None:
            return "unknown"
        if hashlib.sha256(raw).hexdigest() != entry["configuration_sha256"]:
            raise ValueError("Stale semantic policy: configuration content changed")
        cached = store.db.get(prefix("predicate", self.generation, self.predicate_id) + segment(cfg))
        if cached is None or json.loads(cached) != entry:
            raise ValueError("Predicate table does not match this storage generation")
        work.bytes_read += len(cached)
        return entry["decision"]

    def attach(self, store):
        """Restore cached decisions into a rebuilt index only if config content matches."""
        import hashlib

        from rocksdict import WriteBatch

        batch = WriteBatch(raw_mode=True)
        for cfg, entry in self.entries.items():
            raw = store.db[prefix("entity", "method_configuration") + segment(cfg)]
            if hashlib.sha256(raw).hexdigest() != entry["configuration_sha256"]:
                raise ValueError("Cannot restore stale predicate entries")
            key = prefix("predicate", self.generation, self.predicate_id) + segment(cfg)
            present = store.db.get(key)
            if present is not None and json.loads(present) != entry:
                raise ValueError("Existing predicate entry disagrees with immutable manifest")
            if present is None:
                batch[key] = dumps(entry)
        store.db.write(batch)


def hybrid_execute(
    store, hq: HybridQuery, predicates: PredicateTable, plan="P10", *, join="index_nested_loop"
):
    start = perf_counter()
    q = hq.numerical
    store.validate(q)
    if plan not in ("P09", "P10") or join not in ("index_nested_loop", "hash_semijoin"):
        raise ValueError("Unsupported hybrid plan/join")
    if hq.policy_generation != predicates.generation or hq.predicate_id != predicates.predicate_id:
        raise ValueError("Predicate policy/generation mismatch")
    work, decisions, unresolved, matches = Work(), {}, set(), []
    seen_configs = set()

    def accepts(cfg):
        if cfg not in decisions:
            decisions[cfg] = predicates.verify(store, cfg, work)
        if decisions[cfg] == "unknown":
            unresolved.add(cfg)
        return decisions[cfg] == "true"

    if join == "hash_semijoin":
        # A hash semijoin builds configuration membership before visiting claims.
        # This cost is included, even for configs not encountered by the rank scan.
        for cfg in store.stats[store.group(q)]["counts"]["configuration_id"]:
            accepts(cfg)
    work.seeks += 1
    if plan == "P10":
        source = (raw.decode() for _, raw in store.scan(prefix("score", *q.scope, q.metric_id, q.direction)))
    else:
        selected = select_posting(store, q)
        if selected is None:
            from urllib.parse import unquote

            source = (unquote(k.rsplit(b"/", 1)[-1].decode()) for k, _ in store.scan(store.group_prefix(q)))
        else:
            source = (
                raw.decode() for _, raw in store.scan(prefix("posting", *q.scope, q.metric_id, *selected))
            )
    for oid in source:
        work.scanned += 1
        if plan == "P09" and q.filters:
            work.postings += 1
        raw = store.get(oid)
        work.fetches += 1
        work.bytes_read += len(raw)
        row = json.loads(raw)
        cfg = row["configuration_id"]
        if not q.matches(row) or (plan == "P10" and hq.distinct_configurations and cfg in seen_configs):
            continue
        if accepts(cfg):
            seen_configs.add(cfg)
            matches.append(row)
            if plan == "P10" and len(matches) >= q.k:
                break
    if plan == "P09":
        if hq.distinct_configurations:
            best = {}
            # P09 posting order is not score order: replace a config's initial claim by its best claim.
            # Dedup happens after selecting the best numerical claim per config.
            for row in matches:
                cfg = row["configuration_id"]
                if cfg not in best or ranking(q, row) < ranking(q, best[cfg]):
                    best[cfg] = row
            matches = list(best.values())
        work.sorted_rows = len(matches)
        matches = heapq.nsmallest(q.k, matches, key=lambda r: ranking(q, r))
    return {
        "plan": plan,
        "join": join,
        "ids": [r["id"] for r in matches],
        "configuration_ids": [r["configuration_id"] for r in matches],
        "elapsed_ms": (perf_counter() - start) * 1000,
        "work": work.model_dump(),
        "unresolved_configurations": sorted(unresolved),
        "complete_under_frozen_predicate_policy": True,
        "semantic_provenance": predicates.provenance,
        "qualification": "Exact ordering over true decisions in this frozen predicate policy. Unknown decisions excluded; full source semantic truth unverified. Local replay timing excludes inference.",
    }
