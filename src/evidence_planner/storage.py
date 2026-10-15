"""Immutable-generation RocksDB storage, with atomic publication and raw keys.

Each generation lives in its own directory. A failed build has no ready marker;
readers refuse it. New generations never replace a live index in place.
"""

import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from rocksdict import Options, Rdict, WriteBatch

from .models import FILTER_FIELDS, ComparisonScope, Observation, Query


def dumps(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def segment(value):
    return quote(str(value), safe="").encode()


def prefix(*parts):
    return b"/".join(segment(x) for x in parts) + b"/"


def score_key(value, direction):
    # Standard sortable IEEE-754 transform, inverted for descending scans.
    bits = struct.unpack(">Q", struct.pack(">d", 0.0 if value == 0 else value))[0]
    ordered = (~bits & ((1 << 64) - 1)) if bits >> 63 else bits ^ (1 << 63)
    if direction == "higher":
        ordered = ~ordered & ((1 << 64) - 1)
    return f"{ordered:016x}".encode()


class Store:
    def __init__(self, path, *, building=False):
        self.path = Path(path)
        opts = Options(raw_mode=True)
        opts.create_if_missing(building)
        self.db = Rdict(str(self.path), opts)
        self.reuse_kinds = {p for p in ("P11", "P12") if self.db.get(f"meta/reuse/{p}".encode()) == b"true"}
        self.stats = {}
        if not building:
            if self.db.get(b"meta/ready") != b"true":
                self.close()
                raise ValueError("Generation is incomplete; rebuild at a new path")
            if json.loads(self.db[b"meta/manifest"])["schema"] != "engine-v2":
                self.close()
                raise ValueError(
                    "Legacy generation: rebuild at a new path with explicit raw units and factors"
                )
            if self.db.get(b"meta/stats_layout") == b"per-group-v1":
                stats_prefix = b"statistics/"
                self.stats = {
                    key[len(stats_prefix) :].decode(): json.loads(raw) for key, raw in self.scan(stats_prefix)
                }
                expected = json.loads(self.db[b"meta/stats"])["groups"]
                if len(self.stats) != expected:
                    self.close()
                    raise ValueError("Incomplete per-group statistics directory")
            else:
                self.stats = json.loads(self.db[b"meta/stats"])

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def scan(self, key_prefix):
        it = self.db.iter()
        it.seek(key_prefix)
        while it.valid() and it.key().startswith(key_prefix):
            yield it.key(), it.value()
            it.next()
        it.status()

    def get(self, oid):
        return self.db[prefix("obs") + segment(oid)]

    def validate(self, q: Query):
        if q.comparison_scope:
            raw = self.db.get(prefix("entity", "comparison_scope") + segment(q.comparison_scope))
            if raw is None or not json.loads(raw)["verified"]:
                raise ValueError("Unknown or unverified comparison scope")
        if self.group(q) not in self.stats:
            raise ValueError("Metric/scope is not present in this generation")

    @staticmethod
    def group(q):
        return prefix(*q.scope, q.metric_id).decode()

    @staticmethod
    def group_prefix(q, index="scan"):
        return prefix(index, *q.scope, q.metric_id)

    @classmethod
    def build(cls, path, rows: list[Observation], entities, *, bins=64):
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"Immutable generation already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [Observation.model_validate(r.model_dump()) for r in rows]
        ids = [r.id for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate observation IDs")
        registry = {kind: {r["id"] for r in records if "id" in r} for kind, records in entities.items()}
        scopes = {s["id"]: ComparisonScope.model_validate(s) for s in entities.get("comparison_scope", [])}
        for cfg in entities.get("method_configuration", []):
            if cfg["method_id"] not in registry.get("method", set()):
                raise ValueError(f"Dangling method: {cfg['method_id']}")
            if cfg.get("model_id") and cfg["model_id"] not in registry.get("model", set()):
                raise ValueError(f"Dangling model: {cfg['model_id']}")
        members = defaultdict(set)
        evidence_by_id = {e["id"]: e for e in entities.get("evidence", [])}
        metric_by_id = {m["id"]: m for m in entities.get("metric", [])}
        for member in entities.get("conflict_member", []):
            members[member["conflict_id"]].add(member["observation_id"])
        for r in rows:
            if r.conflict_group and (
                r.conflict_group not in registry.get("source_conflict", set())
                or r.id not in members[r.conflict_group]
                or len(members[r.conflict_group]) < 2
            ):
                raise ValueError(f"Missing conflict membership: {r.id}")
            for kind, ref in (
                ("paper", r.paper_id),
                ("method_configuration", r.configuration_id),
                ("evidence", r.evidence_id),
                ("metric", r.metric_id),
                ("benchmark", r.benchmark_id),
                ("reporting_group", r.reporting_group),
            ):
                if ref not in registry.get(kind, set()):
                    raise ValueError(f"Dangling {kind}: {ref}")
            if evidence_by_id[r.evidence_id]["paper_id"] != r.paper_id:
                raise ValueError(f"Evidence/source paper mismatch: {r.id}")
            metric = metric_by_id[r.metric_id]
            if r.unit != metric.get("normalized_unit", metric.get("unit")):
                raise ValueError(f"Metric unit mismatch: {r.id}")
            if r.comparison_scope:
                scope = scopes.get(r.comparison_scope)
                if not scope or scope.benchmark_id != r.benchmark_id or scope.synthetic != r.synthetic:
                    raise ValueError(f"Invalid comparison membership: {r.id}")
        groups = defaultdict(list)
        with cls(path, building=True) as store:
            batch = WriteBatch(raw_mode=True)
            for kind, records in entities.items():
                for record in records:
                    rid = record.get("id") or hashlib.sha256(dumps(record)).hexdigest()
                    batch[prefix("entity", kind) + segment(rid)] = dumps(record)
            for i, r in enumerate(rows):
                raw = r.model_dump()
                batch[prefix("obs") + segment(r.id)] = dumps(raw)
                memberships = [("reporting", r.reporting_group)]
                if r.comparison_scope:
                    memberships.append(("comparison", r.comparison_scope))
                cover = {k: raw[k] for k in ("id", "value", "conflict", *FILTER_FIELDS)}
                for kind, scope_id in memberships:
                    group = (kind, scope_id, r.metric_id)
                    groups[group].append(raw)
                    batch[prefix("scan", *group) + segment(r.id)] = b""
                    for field in FILTER_FIELDS:
                        if raw[field] is not None:
                            batch[prefix("posting", *group, field, raw[field]) + segment(r.id)] = (
                                r.id.encode()
                            )
                    for direction in ("higher", "lower"):
                        # UTF-8 preserves codepoint order for deterministic value/id ties.
                        suffix = score_key(r.value, direction) + b"/" + r.id.encode()
                        batch[prefix("score", *group, direction) + suffix] = r.id.encode()
                        batch[prefix("cover", *group, direction) + suffix] = dumps(cover)
                if (i + 1) % 1000 == 0:
                    store.db.write(batch)
                    batch = WriteBatch(raw_mode=True)
            store.db.write(batch)
            stats = {}
            for group, values in groups.items():
                ordered = sorted(values, key=lambda x: (-x["value"], x["id"]))
                counts, rank_bins = {}, []
                for field in FILTER_FIELDS:
                    counts[field] = {}
                    for r in values:
                        v = r[field]
                        if v is not None:
                            counts[field][v] = counts[field].get(v, 0) + 1
                # Rank-block histograms model filter/score correlation without revealing kth answers.
                width = max(1, (len(ordered) + bins - 1) // bins)
                for start in range(0, len(ordered), width):
                    part = ordered[start : start + width]
                    freq = {f: {} for f in FILTER_FIELDS}
                    for r in part:
                        for f in FILTER_FIELDS:
                            v = r[f]
                            if v is not None:
                                freq[f][v] = freq[f].get(v, 0) + 1
                    rank_bins.append(
                        {"n": len(part), "counts": freq, "valid": sum(not r["conflict"] for r in part)}
                    )
                stats[prefix(*group).decode()] = {
                    "n": len(values),
                    "counts": counts,
                    "rank_bins": rank_bins,
                    "avg_bytes": sum(len(dumps(r)) for r in values) / len(values),
                }
            digest = hashlib.sha256()
            for r in sorted(rows, key=lambda r: r.id):
                digest.update(dumps(r.model_dump()))
            for kind in sorted(entities):
                digest.update(dumps({kind: sorted(entities[kind], key=dumps)}))
            final = WriteBatch(raw_mode=True)
            # A single source-shaped statistics value can exceed 20 MB. Such a
            # value shares an SST data block with nearby metadata, so negative
            # probes can repeatedly decompress it even for tiny entity reads.
            # Keep a small directory and isolate each group's statistics under
            # its own prefix; canonical observation/index semantics are unchanged.
            for group, values in stats.items():
                final[b"statistics/" + group.encode()] = dumps(values)
            final[b"meta/stats"] = dumps({"groups": len(stats)})
            final[b"meta/stats_layout"] = b"per-group-v1"
            final[b"meta/manifest"] = dumps(
                {
                    "schema": "engine-v2",
                    "rows": len(rows),
                    "sha256": digest.hexdigest(),
                    "statistics_layout": "per-group-v1",
                }
            )
            final[b"meta/ready"] = b"true"
            store.db.write(final)
            store.db.flush()
