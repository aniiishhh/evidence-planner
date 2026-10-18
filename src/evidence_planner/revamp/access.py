"""Request-local read accounting shared by the new source operators."""

from collections import Counter

from evidence_planner.storage import dumps


def size(value):
    return len(dumps(value))


class Reads:
    """Count consumed application records/bytes, not physical disk/cache I/O."""

    def __init__(self, store):
        self.store = store
        self.work = Counter()
        self.entities = {}

    def get(self, key):
        if key in self.entities:
            self.work["request_entity_cache_hits"] += 1
            return self.entities[key]
        r = self.store.get(key)
        self.entities[key] = r
        self.work["entity_fetches"] += 1
        self.work["entity_json_bytes"] += size(r)
        return r

    def posting(self, field, value):
        self.work["posting_seeks"] += 1
        ids = self.store.posting(field, value)
        self.work["posting_entries"] += len(ids)
        self.work["posting_value_bytes"] += sum(len(i.encode()) for i in ids)
        return ids

    def links(self, key):
        self.work["relation_seeks"] += 1
        links = self.store.links(key)
        self.work["relation_entries"] += len(links)
        self.work["relation_json_bytes"] += sum(map(size, links))
        return links

    def ordered(self, group, direction, limit):
        self.work["ordered_seeks"] += 1
        rows = self.store.ordered(group, direction=direction, limit=limit)
        self.work["ordered_entries"] += len(rows)
        self.work["cover_json_bytes"] += sum(map(size, rows))
        return rows
