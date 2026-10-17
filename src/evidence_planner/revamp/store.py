"""Read-only canonical evidence access and exact-decimal source-column indexes."""

import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from rocksdict import AccessType, Options, Rdict, WriteBatch

from evidence_planner.revamp.representations import PROTOCOL, validate_records
from evidence_planner.revamp.source_adapter import digest
from evidence_planner.storage import dumps, prefix, segment


def coefficient(value, exponent):
    """Exact fixed-scale integer without Decimal context rounding or float conversion."""
    d = Decimal(value)
    if not d.is_finite():
        raise ValueError("Non-finite indexed value")
    sign, digits, power = d.as_tuple()
    if power < exponent:
        raise ValueError("Inexact decimal scale")
    return (-1 if sign else 1) * int("".join(map(str, digits))) * 10 ** (power-exponent)


def numerical_groups(records):
    groups = defaultdict(list)
    for record in records:
        if record["kind"] == "measurement" and record["data"]["source_numeric_eligible"]:
            groups[record["data"]["group_id"]].append(record)
    return groups


class EvidenceStore:
    def __init__(self, path, *, generation_id=None):
        opts = Options(raw_mode=True)
        opts.create_if_missing(False)
        self.db = Rdict(str(path), opts, access_type=AccessType.read_only())
        try:
            self.manifest = json.loads(self.db[b"meta/manifest"])
            if self.db.get(b"meta/ready") != b"true" or self.manifest["protocol"] != PROTOCOL:
                raise ValueError("Incomplete or incompatible evidence store")
            if generation_id is not None and self.manifest["generation_id"] != generation_id:
                raise ValueError("Wrong RocksDB generation")
            self.stats = json.loads(self.db[b"meta/statistics"])
        except BaseException:
            self.close()
            raise

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def scan(self, key_prefix):
        iterator = self.db.iter()
        iterator.seek(key_prefix)
        while iterator.valid() and iterator.key().startswith(key_prefix):
            yield iterator.key(), iterator.value()
            iterator.next()
        iterator.status()

    def get(self, key):
        raw = self.db.get(prefix("entity") + segment(key))
        if raw is None:
            raise KeyError(key)
        return json.loads(raw)

    def records(self, kind=None):
        if kind is None:
            return [json.loads(v) for _, v in self.scan(prefix("entity"))]
        return [self.get(v.decode()) for _, v in self.scan(prefix("posting", "kind", kind))]

    def posting(self, field, value):
        if field not in {"kind", "paper_id", "parent", "region_id"}:
            raise ValueError("Unsupported posting field")
        return [v.decode() for _, v in self.scan(prefix("posting", field, value))]

    def links(self, record_id):
        return [json.loads(v) for _, v in self.scan(prefix("relation", record_id))]

    def ordered(self, group_id, *, direction="lower", limit=None):
        if direction not in {"higher", "lower"} or limit is not None and limit < 1:
            raise ValueError("Invalid numerical direction or limit")
        out = []
        for _, raw in self.scan(prefix("numeric", group_id, direction)):
            out.append(json.loads(raw))
            if limit is not None and len(out) >= limit:
                break
        return out

    @classmethod
    def build(cls, path, records, representations, generation_id):
        validate_records(records, representations)
        path = Path(path)
        if path.exists():
            raise FileExistsError("Immutable RocksDB store already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        opts = Options(raw_mode=True)
        opts.create_if_missing(True)
        db = Rdict(str(path), opts)
        stats = {"records": len(records), "kinds": dict(Counter(r["kind"] for r in records)),
                 "papers": dict(Counter(r["paper_id"] for r in records)), "numeric_groups": {},
                 "numerical_contract": "Exact stored source-column values only; no scientific comparison scope is verified."}
        try:
            batch = WriteBatch(raw_mode=True)
            for i, r in enumerate(records):
                batch[prefix("entity") + segment(r["id"])] = dumps(r)
                fields = [("kind", r["kind"]), ("paper_id", r["paper_id"]),
                          *[("parent", k) for k in r["parent_ids"]]]
                if r["data"].get("region_id"):
                    fields.append(("region_id", r["data"]["region_id"]))
                for field, value in fields:
                    batch[prefix("posting", field, value) + segment(r["id"])] = r["id"].encode()
                if r["kind"] == "link":
                    e = r["data"]
                    for own, other, direction in ((e["from_id"], e["to_id"], "out"), (e["to_id"], e["from_id"], "in")):
                        batch[prefix("relation", own, direction, e["relation"]) + segment(r["id"])] = dumps(
                            {"other_id": other, "relation": e["relation"], "direction": direction,
                             "support_status": e["support_status"], "link_id": r["id"]})
                if (i+1) % 500 == 0:
                    db.write(batch)
                    batch = WriteBatch(raw_mode=True)
            for gid, members in numerical_groups(records).items():
                values = [r["data"]["value"]["raw_decimal"] for r in members]
                exponent = min(Decimal(v).as_tuple().exponent for v in values)
                integers = [coefficient(v, exponent) for v in values]
                lo, hi = min(integers), max(integers)
                width = len(str(hi-lo))
                stats["numeric_groups"][gid] = {"count": len(members), "exponent": exponent,
                    "minimum": values[integers.index(lo)], "maximum": values[integers.index(hi)],
                    "unit": members[0]["data"]["value"]["unit"], "region_id": members[0]["data"]["region_id"],
                    "average_record_bytes": sum(len(dumps(r)) for r in members)/len(members)}
                for r, number in zip(members, integers, strict=True):
                    cover = {"id": r["id"], "value": r["data"]["value"]["raw_decimal"],
                             "unit": r["data"]["value"]["unit"], "row_id": r["data"]["row_id"],
                             "configuration_id": r["data"]["configuration_id"], "comparison_verified": False}
                    for direction, order in (("lower", number-lo), ("higher", hi-number)):
                        key = prefix("numeric", gid, direction) + str(order).zfill(width).encode() + b"/" + segment(r["id"])
                        batch[key] = dumps(cover)
            for r in representations:
                batch[prefix("search") + segment(r["id"])] = dumps(r)
                batch[prefix("search_parent", r["parent_id"]) + segment(r["id"])] = r["id"].encode()
            batch[b"meta/statistics"] = dumps(stats)
            batch[b"meta/manifest"] = dumps({"protocol": PROTOCOL, "generation_id": generation_id,
                                              "canonical_sha256": digest(records), "search_sha256": digest(representations)})
            batch[b"meta/ready"] = b"true"
            db.write(batch)
            db.flush()
        finally:
            db.close()
        return stats

    def verify(self, records, representations):
        if self.manifest["canonical_sha256"] != digest(records) or self.manifest["search_sha256"] != digest(representations):
            raise ValueError("Canonical inputs do not match RocksDB")
        if {r["id"]: r for r in self.records()} != {r["id"]: r for r in records}:
            raise ValueError("Stored canonical records differ")
        postings = {}
        for r in records:
            fields = [("kind", r["kind"]), ("paper_id", r["paper_id"]), *[("parent", p) for p in r["parent_ids"]]]
            if r["data"].get("region_id"):
                fields.append(("region_id", r["data"]["region_id"]))
            for field, value in fields:
                postings[prefix("posting", field, value) + segment(r["id"])] = r["id"].encode()
        if dict(self.scan(prefix("posting"))) != postings:
            raise ValueError("Metadata postings differ from canonical membership")
        numeric_entries = 0
        for group_id, members in numerical_groups(records).items():
            for direction in ("lower", "higher"):
                expected = sorted(members, key=lambda r: (
                    Decimal(r["data"]["value"]["raw_decimal"]).copy_negate() if direction == "higher" else
                    Decimal(r["data"]["value"]["raw_decimal"]), r["id"]))
                covers = [{"id": r["id"], "value": r["data"]["value"]["raw_decimal"], "unit": r["data"]["value"]["unit"],
                           "row_id": r["data"]["row_id"], "configuration_id": r["data"]["configuration_id"],
                           "comparison_verified": False} for r in expected]
                if self.ordered(group_id, direction=direction) != covers:
                    raise ValueError("Exact numerical covering order differs")
                numeric_entries += len(covers)
        if sum(1 for _ in self.scan(prefix("numeric"))) != numeric_entries:
            raise ValueError("Unexpected numerical index membership")
        if {r["id"]: r for _, v in self.scan(prefix("search")) for r in [json.loads(v)]} != {r["id"]: r for r in representations}:
            raise ValueError("Vector record mappings differ from RocksDB")
        return {"canonical_records": len(records), "search_records": len(representations),
                "numeric_groups": len(numerical_groups(records)), "foreign_keys": "checked", "postings": "checked",
                "numeric_coverings": "agree_with_decimal_reference"}
