"""Generation-bound auxiliary RocksDB column postings and decimal covering indexes."""

import errno
import json
import os
import shutil
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from rocksdict import AccessType, Options, Rdict

from evidence_planner.revamp.source_adapter import digest, sha
from evidence_planner.revamp.store import coefficient
from evidence_planner.storage import dumps, prefix


class NativeIndex:
    def __init__(self, root, catalog, generation):
        binding = {
            "generation": generation,
            "implementation": sha(__file__),
            "catalog": sha(Path(__file__).with_name("native_catalog.py")),
            "membership": digest({gid: g["record_ids"] for gid, g in catalog.columns.items()}),
        }
        self.identity = digest(binding)
        path = Path(root) / "data/revamp/native-index" / self.identity
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + "." + uuid4().hex)
            options = Options(raw_mode=True)
            options.create_if_missing(True)
            db = Rdict(str(temporary), options)
            try:
                for gid, group in catalog.columns.items():
                    for oid in group["record_ids"]:
                        db[prefix("column", gid) + oid.encode().hex().encode()] = oid.encode()
                    facts = [
                        catalog.facts[i]
                        for i in group["record_ids"]
                        if i in catalog.facts and catalog.facts[i]["data"]["value"]["kind"] == "printed"
                    ]
                    if not facts:
                        continue
                    values = [r["data"]["value"]["raw_decimal"] for r in facts]
                    exponent = min(Decimal(v).as_tuple().exponent for v in values)
                    numbers = [coefficient(v, exponent) for v in values]
                    lo, hi = min(numbers), max(numbers)
                    width = len(str(hi - lo))
                    for fact, value in zip(facts, numbers, strict=True):
                        for direction, offset in (("lower", value - lo), ("higher", hi - value)):
                            key = (
                                prefix("order", gid, direction)
                                + str(offset).zfill(width).encode()
                                + b"/"
                                + fact["id"].encode().hex().encode()
                            )
                            db[key] = dumps(
                                {
                                    "id": fact["id"],
                                    "value": fact["data"]["value"]["raw_decimal"],
                                    "row_id": fact["data"]["row_id"],
                                }
                            )
                db[b"binding"] = dumps(binding)
                db[b"ready"] = b"true"
                db.flush()
            finally:
                db.close()
            try:
                os.rename(temporary, path)
            except OSError as error:
                if error.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                    raise
                shutil.rmtree(temporary)
                # A concurrent builder won publication; validate its binding below.
        options = Options(raw_mode=True)
        options.create_if_missing(False)
        self.db = Rdict(str(path), options, access_type=AccessType.read_only())
        if self.db.get(b"ready") != b"true" or json.loads(self.db[b"binding"]) != binding:
            self.close()
            raise ValueError("Auxiliary index does not match source generation/catalog")

    def scan(self, key):
        iterator = self.db.iter()
        iterator.seek(key)
        while iterator.valid() and iterator.key().startswith(key):
            yield iterator.value()
            iterator.next()
        iterator.status()

    def posting(self, gid):
        return [v.decode() for v in self.scan(prefix("column", gid))]

    def ordered(self, gid, direction, limit=None):
        out = []
        for raw in self.scan(prefix("order", gid, direction)):
            out.append(json.loads(raw))
            if limit is not None and len(out) >= limit:
                break
        return out

    def close(self):
        self.db.close()
