"""Durable RocksDB text records, coverings and vector metadata postings."""

import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from rocksdict import AccessType, Options, Rdict, WriteBatch

from .models import Work
from .storage import dumps, prefix

FIELDS = ("paper_id", "label")


class VectorMetadata:
    def __init__(self, index_path, records, generation):
        self.path = Path(index_path) / "metadata.rocks"
        if not self.path.exists():
            start = perf_counter()
            with tempfile.TemporaryDirectory(prefix="metadata-building-", dir=Path(index_path)) as temp:
                built = Path(temp) / "db"
                opts = Options(raw_mode=True)
                opts.create_if_missing(True)
                db = Rdict(str(built), opts)
                counts = {f: defaultdict(int) for f in FIELDS}
                try:
                    batch = WriteBatch(raw_mode=True)
                    for pos, record in enumerate(records):
                        position = pos.to_bytes(8, "big")
                        batch[b"record/" + position] = dumps(record)
                        cover = {f: record.get(f) for f in FIELDS}
                        batch[b"cover/" + position] = dumps(cover)
                        for f in FIELDS:
                            if cover[f] is not None:
                                counts[f][cover[f]] += 1
                                batch[prefix("posting", f, cover[f]) + position] = position
                        if (pos + 1) % 1000 == 0:
                            db.write(batch)
                            batch = WriteBatch(raw_mode=True)
                    batch[b"meta/generation"] = generation.encode()
                    batch[b"meta/stats"] = dumps(
                        {"n": len(records), "counts": counts, "build_ms": (perf_counter() - start) * 1000}
                    )
                    db.write(batch)
                    db.flush()
                finally:
                    db.close()
                try:
                    built.rename(self.path)
                except FileExistsError:
                    pass
        self.db = Rdict(str(self.path), Options(raw_mode=True), access_type=AccessType.read_only())
        if self.db.get(b"meta/generation") != generation.encode():
            self.close()
            raise ValueError("Metadata index does not match this vector generation")
        self.stats = json.loads(self.db[b"meta/stats"])

    def close(self):
        self.db.close()

    def estimate(self, filters):
        n = self.stats["n"]
        if len(filters) == 1:
            field, value = next(iter(filters.items()))
            return self.stats["counts"][field].get(value, 0)
        p = 1.0
        for f, v in filters.items():
            p *= self.stats["counts"][f].get(v, 0) / max(1, n)
        return min(n, math.ceil(n * p))

    def matches(self, position, filters, work):
        raw = self.db[b"cover/" + position.to_bytes(8, "big")]
        work.fetches += 1
        work.bytes_read += len(raw)
        values = json.loads(raw)
        return all(values.get(f) == v for f, v in filters.items())

    def positions(self, filters, work=None):
        if not filters:
            return list(range(self.stats["n"]))
        work = work or Work()
        field = min(filters, key=lambda f: self.stats["counts"][f].get(filters[f], 0))
        key_prefix = prefix("posting", field, filters[field])
        it = self.db.iter()
        it.seek(key_prefix)
        work.seeks += 1
        positions = []
        residual = {f: v for f, v in filters.items() if f != field}
        while it.valid() and it.key().startswith(key_prefix):
            work.postings += 1
            raw = it.value()
            work.bytes_read += len(raw)
            pos = int.from_bytes(raw, "big")
            if not residual or self.matches(pos, residual, work):
                positions.append(pos)
            it.next()
        it.status()
        return positions

    def record(self, position):
        return json.loads(self.db[b"record/" + position.to_bytes(8, "big")])
