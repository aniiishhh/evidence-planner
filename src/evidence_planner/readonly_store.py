"""Read an immutable observation generation while its cache writer is live."""

import json
from pathlib import Path

from rocksdict import AccessType, Options, Rdict

from .storage import Store


class ReadOnlyStore(Store):
    """Use the same access paths with a genuinely read-only RocksDB handle.

    The evaluated writable Store remains unchanged. This constructor repeats its
    ready/schema/statistics checks and is used only for publication verification.
    Observation generations are immutable; concurrent cache writes are separate.
    """

    def __init__(self, path):
        self.path = Path(path)
        options = Options(raw_mode=True)
        options.create_if_missing(False)
        self.db = Rdict(str(self.path), options, access_type=AccessType.read_only())
        try:
            if self.db.get(b"meta/ready") != b"true":
                raise ValueError("Generation is incomplete")
            if json.loads(self.db[b"meta/manifest"])["schema"] != "engine-v2":
                raise ValueError("Legacy generation cannot be read as engine-v2")
            self.reuse_kinds = {
                p for p in ("P11", "P12") if self.db.get(f"meta/reuse/{p}".encode()) == b"true"
            }
            if self.db.get(b"meta/stats_layout") == b"per-group-v1":
                self.stats = {
                    key[len(b"statistics/") :].decode(): json.loads(raw)
                    for key, raw in self.scan(b"statistics/")
                }
                if len(self.stats) != json.loads(self.db[b"meta/stats"])["groups"]:
                    raise ValueError("Incomplete per-group statistics directory")
            else:
                self.stats = json.loads(self.db[b"meta/stats"])
        except BaseException:
            self.close()
            raise
