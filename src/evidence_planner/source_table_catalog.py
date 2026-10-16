"""Generation-bound source row/column identities, retaining no measurement values."""

import hashlib
import json
from collections import defaultdict

from .models import Observation
from .source_table_contracts import SourceTableQuery
from .storage import dumps


def source_row(paper_id, configuration):
    axes = configuration.get("source_axes", [])
    if axes:
        # Only whitespace/case is normalized. Stars, model versions, conditions,
        # field names and roles remain part of the source-row identity.
        identity = sorted(
            (
                a.get("role", "source_field"),
                " ".join(a["header"].split()).casefold(),
                " ".join(a["text"].split()).casefold(),
            )
            for a in axes
        )
        label = "; ".join(f"{a['header']}: {a['text']}" for a in axes)
    else:
        identity, label = configuration["id"], configuration.get("name", configuration["id"])
    rid = "source-row-" + hashlib.sha256(dumps([paper_id, identity])).hexdigest()[:24]
    return rid, label, axes


class SourceTableCatalog:
    """Metadata sidecar. Numeric cell values are fetched from RocksDB at execution."""

    def __init__(self, data):
        entities = data["entities"]
        # Bind to the exact canonical generation, including all source entities.
        digest = hashlib.sha256()
        observations = sorted(
            (Observation.model_validate(o) for o in data["observations"]), key=lambda o: o.id
        )
        for observation in observations:
            digest.update(dumps(observation.model_dump()))
        for kind in sorted(entities):
            digest.update(dumps({kind: sorted(entities[kind], key=dumps)}))
        self.generation = digest.hexdigest()
        self.columns, self.rows, self.members, self.observations = {}, {}, defaultdict(list), {}
        self.cells = defaultdict(list)
        self.configuration_members = defaultdict(list)
        configs = {r["id"]: r for r in entities["method_configuration"]}
        groups = {r["id"]: r for r in entities["reporting_group"]}
        sources = {r["id"]: r for r in entities["evidence"]}
        for observation in observations:
            o = observation.model_dump()
            group = groups[o["reporting_group"]]
            if not isinstance(group.get("table_index"), int) or group["table_index"] < 0:
                continue  # Non-table mock/fixture scopes retain their existing interface.
            source = sources[o["evidence_id"]]
            if group["paper_id"] != o["paper_id"] or source.get("table_index") != group["table_index"]:
                raise ValueError("Observation source-table identity disagrees with its reporting group")
            cfg = configs[o["configuration_id"]]
            rid, label, axes = source_row(o["paper_id"], cfg)
            cid = (
                "source-column-"
                + hashlib.sha256(dumps([o["reporting_group"], o["metric_id"]])).hexdigest()[:24]
            )
            column = dict(
                id=cid,
                paper_id=o["paper_id"],
                table_index=group["table_index"],
                reporting_group=o["reporting_group"],
                metric_id=o["metric_id"],
                unit=o["unit"],
                header=group["header"],
                context_axes=group.get("context_axes", []),
                coverage=group.get("coverage", "unknown"),
            )
            if cid in self.columns and self.columns[cid] != column:
                raise ValueError("Source column has inconsistent measurement metadata")
            self.columns[cid] = column
            self.rows[rid] = dict(id=rid, paper_id=o["paper_id"], label=label, source_axes=axes)
            # No numeric values/raw decimals are retained in this catalog.
            member = {k: o[k] for k in ("id", "configuration_id", "agent_kind", "conflict")}
            member.update(row_id=rid, column_id=cid, payload_bytes=len(dumps(o)))
            self.observations[o["id"]] = member
            self.members[cid].append(member)
            self.cells[cid, rid].append(member)
            self.configuration_members[cid, member["configuration_id"]].append(member)

    def bind(self, store):
        if json.loads(store.db[b"meta/manifest"])["sha256"] != self.generation:
            raise ValueError("Source table catalog belongs to another observation generation")

    @staticmethod
    def included(member, q):
        return (q.agent_kind is None or member["agent_kind"] == q.agent_kind) and (
            q.include_conflicts or not member["conflict"]
        )

    def validate(self, q: SourceTableQuery):
        for cid in q.columns:
            column = self.columns.get(cid)
            if (
                column is None
                or column["paper_id"] != q.paper_id
                or column["table_index"] not in q.table_indices
            ):
                raise ValueError("A projected column is outside the declared paper/tables")
        if {self.columns[c]["table_index"] for c in q.columns} != set(q.table_indices):
            raise ValueError("Every declared table needs an explicitly selected column")
        available = {m["row_id"] for cid in q.columns for m in self.members[cid] if self.included(m, q)}
        if q.rows is not None and set(q.rows) - available:
            raise ValueError("A requested row has no stored claim under this source/filter selection")
        if q.operation == "difference":
            for cell in (q.left, q.right):
                if cell.row_id not in available:
                    raise ValueError("Difference row is outside the selected source relation")
            a, b = self.columns[q.left.column_id], self.columns[q.right.column_id]
            if (a["metric_id"], a["unit"]) != (b["metric_id"], b["unit"]):
                raise ValueError("Difference operands must share the same metric and unit")
        if q.operation == "rank" and q.rank_axis == "columns":
            if len({(self.columns[c]["metric_id"], self.columns[c]["unit"]) for c in q.columns}) != 1:
                raise ValueError("Ranked columns must share the same metric and unit")
        return available

    def resolve(self, q):
        available = self.validate(q)
        if q.operation == "difference":
            return available, sorted({q.left.row_id, q.right.row_id})
        selected = set(q.rows) if q.rows is not None else available
        if q.operation == "rank":
            # Early stopping is valid only for a single-valued rank relation.
            for rid in selected:
                for cid in q.columns if q.rank_axis == "columns" else [q.rank_column]:
                    claims = [m for m in self.cells[cid, rid] if self.included(m, q)]
                    if len(claims) > 1:
                        raise ValueError("Ambiguous rank cell: repeated claims require an explicit aggregate")
            return available, sorted(selected)
        return available, sorted(selected, key=lambda rid: (self.rows[rid]["label"].casefold(), rid))[: q.k]

    def selected_rows(self, q):
        return self.resolve(q)[1]

    def describe(self, paper_id, table_indices=None):
        columns = [
            c
            for c in self.columns.values()
            if c["paper_id"] == paper_id and (table_indices is None or c["table_index"] in table_indices)
        ]
        row_ids = {m["row_id"] for c in columns for m in self.members[c["id"]]}
        return dict(
            generation=self.generation,
            columns=columns,
            rows=[self.rows[r] for r in sorted(row_ids)],
            qualification="Literal printed field joins within explicitly selected source tables; no cross-paper entity equivalence or experimental comparability is implied. No measurement values are exposed in this translation catalog.",
        )
