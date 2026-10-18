"""Expanded-generation builder with an order-preserving numerical tie suffix.

The historical store builder remains hash-bound. Its percent-escaped IDs do not
preserve raw ID order when one row index prefixes another (r1: versus r10:).
Hex-encoded UTF-8 IDs preserve the shared scan/rank tie contract exactly.
"""

import json
from pathlib import Path

from rocksdict import Options, Rdict, WriteBatch

from evidence_planner.revamp.store import EvidenceStore as HistoricalStore
from evidence_planner.storage import dumps, prefix


class EvidenceStore(HistoricalStore):
    @classmethod
    def build(cls, path, records, representations, generation_id):
        stats = super().build(path, records, representations, generation_id)
        opts = Options(raw_mode=True)
        opts.create_if_missing(False)
        db = Rdict(str(Path(path)), opts)
        try:
            entries = []
            iterator = db.iter()
            iterator.seek(prefix("numeric"))
            while iterator.valid() and iterator.key().startswith(prefix("numeric")):
                entries.append((iterator.key(), iterator.value()))
                iterator.next()
            iterator.status()
            del iterator
            batch = WriteBatch(raw_mode=True)
            for key, raw in entries:
                batch.delete(key)
            for key, raw in entries:
                oid = json.loads(raw)["id"]
                batch[key.rsplit(b"/", 1)[0] + b"/" + oid.encode("utf-8").hex().encode("ascii")] = raw
            manifest = json.loads(db[b"meta/manifest"])
            manifest["numeric_tie_encoding"] = "utf8_hex_lexicographic"
            batch[b"meta/manifest"] = dumps(manifest)
            db.write(batch)
            db.flush()
        finally:
            db.close()
        return stats
