"""Plan source-column scans, row probes and ranking with late projection.

Legacy P01-P04 implementations and calibrations remain unchanged. Composition
overhead needs its own calibration; inner-path estimates alone never masquerade
as a calibrated full-query cost.
"""

import hashlib
import json
import math
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from time import perf_counter

import numpy as np
from scipy.optimize import nnls

from .analytical_access import _assign_number
from .executor import execute
from .models import Query, Work
from .planner import cardinality, estimate
from .source_table_contracts import SOURCE_TABLE_PROTOCOL, SourceTableQuery
from .storage import dumps, prefix

STRATEGIES = ("column_scans", "row_probes", "rank_then_project")
OUTER_FEATURES = (
    "setup",
    "id_tests",
    "hydrations",
    "hydrated_bytes",
    "joined_cells",
    "sort_work",
    "arithmetic",
    "probe_preparations",
    "catalog_population",
)


def outer_features(work):
    return np.asarray([work.get(key, 0) for key in OUTER_FEATURES], dtype="float64")


class CompositionCosts:
    def __init__(self, weights):
        self.weights = np.asarray([weights[k] for k in OUTER_FEATURES], dtype="float64")
        if not np.isfinite(self.weights).all() or (self.weights < 0).any():
            raise ValueError("Composition coefficients must be finite and nonnegative")

    @classmethod
    def fit(cls, samples):
        x = np.asarray([outer_features(s["outer_work"]) for s in samples])
        y = np.asarray([s["outer_elapsed_ms"] for s in samples])
        scale = np.maximum(np.linalg.norm(x, axis=0), 1e-12)
        weights, _ = nnls(x / scale, y)
        return cls(dict(zip(OUTER_FEATURES, weights / scale, strict=True)))

    def predict(self, work):
        return float(outer_features(work) @ self.weights)

    def as_dict(self):
        return dict(zip(OUTER_FEATURES, map(float, self.weights), strict=True))


class SourceTablePlanner:
    def __init__(self, catalog, numerical_costs, composition_costs=None):
        self.catalog, self.numerical, self.composition = catalog, numerical_costs, composition_costs

    def _child(self, store, column, q, *, cfg=None, demand=None, probe=False):
        filters = {"paper_id": q.paper_id}
        if q.agent_kind is not None:
            filters["agent_kind"] = q.agent_kind
        if cfg:
            filters["configuration_id"] = cfg
        native = Query(
            metric_id=column["metric_id"],
            reporting_group=column["reporting_group"],
            filters=filters,
            k=demand
            or store.stats[
                store.group(Query(metric_id=column["metric_id"], reporting_group=column["reporting_group"]))
            ]["n"],
            direction=q.direction,
            include_conflicts=q.include_conflicts,
        )
        if probe:
            stats = store.stats[store.group(native)]
            posting = min(stats["counts"][f].get(v, 0) for f, v in filters.items())
            matches = sum(
                self.catalog.included(m, q) and m["configuration_id"] == cfg
                for m in self.catalog.configuration_members[column["id"], cfg]
            )
            work = Work(scanned=posting, fetches=posting, postings=posting, sorted_rows=matches, seeks=1)
            plan, cost = "P02", self.numerical.predict("P02", work, native.k)
        else:
            cards = cardinality(store, native)
            alternatives = [
                (p, self.numerical.predict(p, estimate(store, native, p, cardinalities=cards), native.k))
                for p in ("P01", "P02", "P03", "P04")
            ]
            plan, cost = min(alternatives, key=lambda pair: pair[1])
        return dict(column_id=column["id"], query=native.model_dump(), plan=plan, estimated_ms=cost)

    def _probes(self, store, q, column_ids, row_ids):
        children = []
        for cid in column_ids:
            for rid in row_ids:
                configs = defaultdict(int)
                for member in self.catalog.cells[cid, rid]:
                    if self.catalog.included(member, q):
                        configs[member["configuration_id"]] += 1
                for cfg, count in sorted(configs.items()):
                    children.append(
                        self._child(store, self.catalog.columns[cid], q, cfg=cfg, demand=count, probe=True)
                    )
        return children

    def _probe_cost(self, store, q, column_ids, row_ids):
        """Aggregate P02 work without constructing every speculative child query."""
        weights = self.numerical.as_dict()
        posting_rows = topk_work = probes = 0
        for cid in column_ids:
            column = self.catalog.columns[cid]
            stats = store.stats[prefix("reporting", column["reporting_group"], column["metric_id"]).decode()]
            for rid in row_ids:
                configs = defaultdict(int)
                for member in self.catalog.cells[cid, rid]:
                    if self.catalog.included(member, q):
                        configs[member["configuration_id"]] += 1
                for cfg, count in configs.items():
                    if count > 10000:
                        raise ValueError(
                            "A source cell exceeds the native result contract; an explicit aggregate is required"
                        )
                    counts = [
                        stats["counts"]["configuration_id"].get(cfg, 0),
                        stats["counts"]["paper_id"].get(q.paper_id, 0),
                    ]
                    if q.agent_kind is not None:
                        counts.append(stats["counts"]["agent_kind"].get(q.agent_kind, 0))
                    posting_rows += min(counts)
                    topk_work += count * math.log2(count + 1)
                    probes += 1
        return (
            probes * (weights["setup"] + weights["seek"])
            + posting_rows * (weights["scan"] + weights["fetch"] + weights["posting"])
            + topk_work * weights["topk_work"]
        ), probes

    def _outer_estimate(self, q, members, row_count):
        # payload_bytes are source-generation statistics, never values read to pick a route.
        work = dict(
            setup=1,
            id_tests=len(members),
            hydrations=len(members),
            hydrated_bytes=sum(m["payload_bytes"] for m in members),
            joined_cells=row_count * len(q.columns),
            sort_work=row_count * math.log2(q.k + 1) if q.operation == "rank" else 0,
            arithmetic=int(q.operation == "difference"),
            probe_preparations=0,
            catalog_population=sum(len(self.catalog.members[c]) for c in q.columns),
        )
        if q.operation == "rank":
            count = (
                sum(m["column_id"] == q.rank_column for m in members)
                if q.rank_axis == "rows"
                else len(members)
            )
            work["sort_work"] = count * math.log2(q.k + 1)
            work["joined_cells"] = min(q.k, count) * (len(q.columns) if q.rank_axis == "rows" else 1)
        return work

    def choose(self, store, query):
        start = perf_counter()
        q = SourceTableQuery.model_validate(query) if isinstance(query, dict) else query
        self.catalog.bind(store)
        _, row_ids = self.catalog.resolve(q)
        included = [m for cid in q.columns for m in self.catalog.members[cid] if self.catalog.included(m, q)]
        row_set = set(row_ids)
        wanted = [m for m in included if m["row_id"] in row_set]
        candidates, rejected = [], []
        if all(
            store.stats[
                store.group(
                    Query(
                        metric_id=self.catalog.columns[cid]["metric_id"],
                        reporting_group=self.catalog.columns[cid]["reporting_group"],
                    )
                )
            ]["n"]
            <= 10000
            for cid in q.columns
        ):
            children = [self._child(store, self.catalog.columns[cid], q) for cid in q.columns]
            outer = self._outer_estimate(q, wanted, len(row_ids))
            outer["id_tests"] = len(included)
            candidates.append(dict(strategy="column_scans", children=children, estimated_outer_work=outer))
        else:
            # Legacy native top-k has an explicit 10K result cap. Never truncate
            # a full-column materialization to evade it; other shapes may apply.
            rejected.append(
                dict(strategy="column_scans", reason="Full column exceeds the native result contract")
            )
        probe_ms, probe_count = self._probe_cost(store, q, q.columns, row_ids)
        probe_outer = self._outer_estimate(q, wanted, len(row_ids))
        probe_outer["probe_preparations"] = probe_count
        candidates.append(
            dict(
                strategy="row_probes",
                children=[],
                deferred_row_probes=True,
                estimated_late_probe_ms=probe_ms,
                estimated_outer_work=probe_outer,
            )
        )
        if q.operation == "rank" and q.rank_axis == "rows" and (q.rows is None or len(q.rows) == 1):
            col = self.catalog.columns[q.rank_column]
            cfg = None
            if q.rows is not None:
                matches = [
                    m for m in self.catalog.cells[q.rank_column, q.rows[0]] if self.catalog.included(m, q)
                ]
                if not matches:
                    raise ValueError("Requested rank row has no stored rank measurement")
                cfg = matches[0]["configuration_id"]
            rank = self._child(store, col, q, cfg=cfg, demand=q.k)
            rank_members = [
                m
                for m in self.catalog.members[q.rank_column]
                if self.catalog.included(m, q) and m["row_id"] in row_set
            ]
            count = min(q.k, len(rank_members))
            fraction = count / max(1, len(rank_members))
            rank_rows = {m["row_id"] for m in rank_members}
            late_ms, late_count = self._probe_cost(
                store, q, [c for c in q.columns if c != q.rank_column], rank_rows
            )
            outer = self._outer_estimate(q, [m for m in wanted if m["row_id"] in rank_rows], len(rank_rows))
            outer.update(
                {k: v * fraction for k, v in outer.items() if k not in ("setup", "catalog_population")}
            )
            outer["sort_work"] = count * math.log2(q.k + 1)
            outer["joined_cells"] = count * len(q.columns)
            outer["probe_preparations"] = late_count * fraction
            candidates.append(
                dict(
                    strategy="rank_then_project",
                    children=[rank],
                    estimated_late_probe_ms=late_ms * fraction,
                    estimated_outer_work=outer,
                    estimate_assumption="Uniform projected-cell fanout among eligible rank rows; no actual rank values inspected",
                )
            )
        else:
            rejected.append(
                dict(
                    strategy="rank_then_project",
                    reason="Requires ranking with an unrestricted or single named rank row",
                )
            )
        for candidate in candidates:
            candidate["query_hash"] = hashlib.sha256(dumps(q.model_dump())).hexdigest()
            candidate["generation"] = self.catalog.generation
            candidate["estimated_child_ms"] = sum(
                c["estimated_ms"] for c in candidate["children"]
            ) + candidate.get("estimated_late_probe_ms", 0)
            candidate["estimated_outer_ms"] = (
                self.composition.predict(candidate["estimated_outer_work"]) if self.composition else None
            )
            candidate["estimated_ms"] = (
                candidate["estimated_child_ms"] + candidate["estimated_outer_ms"]
                if self.composition
                else None
            )
        selected = (
            min(candidates, key=lambda c: c["estimated_ms"])["strategy"]
            if self.composition
            else candidates[0]["strategy"]
        )
        return dict(
            protocol=SOURCE_TABLE_PROTOCOL,
            selected=selected,
            candidates=candidates,
            rejected=rejected,
            planning_ms=(perf_counter() - start) * 1000,
            fallback=None
            if self.composition
            else "No composition calibration; exact first eligible shape. Child estimates alone do not select a purported full-query winner.",
            generation=self.catalog.generation,
        )

    def execute(self, store, query, candidate):
        start = perf_counter()
        q = SourceTableQuery.model_validate(query) if isinstance(query, dict) else query
        self.catalog.bind(store)
        available, row_ids = self.catalog.resolve(q)
        if candidate["strategy"] not in STRATEGIES:
            raise ValueError("Unknown source-table strategy")
        if (
            candidate.get("query_hash") != hashlib.sha256(dumps(q.model_dump())).hexdigest()
            or candidate.get("generation") != self.catalog.generation
        ):
            raise ValueError("Prepared source-table plan belongs to another query or generation")
        cells, results = defaultdict(list), []
        outer = dict.fromkeys(OUTER_FEATURES, 0)
        outer.update(setup=1)
        outer["catalog_population"] = sum(len(self.catalog.members[c]) for c in q.columns)

        def consume(children, wanted_rows):
            wanted_set = set(wanted_rows)
            for child in children:
                native = Query.model_validate(child["query"])
                result = execute(store, native, child["plan"])
                results.append(
                    dict(column_id=child["column_id"], query=child["query"], **result.model_dump())
                )
                for oid in result.ids:
                    outer["id_tests"] += 1
                    member = self.catalog.observations[oid]
                    if member["column_id"] != child["column_id"]:
                        raise ValueError("Executed claim belongs to another source column")
                    if member["row_id"] in wanted_set:
                        raw = store.get(oid)
                        outer["hydrations"] += 1
                        outer["hydrated_bytes"] += len(raw)
                        cells[child["column_id"], member["row_id"]].append(json.loads(raw))

        if candidate.get("deferred_row_probes"):
            children = self._probes(store, q, q.columns, row_ids)
            outer["probe_preparations"] += len(children)
        else:
            children = candidate["children"]
        consume(children, row_ids)
        if candidate["strategy"] == "rank_then_project":
            rank_claims = [o for (cid, rid), claims in cells.items() if cid == q.rank_column for o in claims]
            row_ids = [
                self.catalog.observations[o["id"]]["row_id"]
                for o in sorted(
                    rank_claims,
                    key=lambda o: (
                        (-o["value"] if q.direction == "higher" else o["value"]),
                        o["id"],
                    ),
                )[: q.k]
            ]
            outer["sort_work"] = len(rank_claims) * math.log2(q.k + 1)
            late = self._probes(store, q, [c for c in q.columns if c != q.rank_column], row_ids)
            outer["probe_preparations"] += len(late)
            consume(late, row_ids)
        elif q.operation == "rank" and q.rank_axis == "rows":
            ranked = []
            for rid in row_ids:
                claims = cells[q.rank_column, rid]
                if claims:
                    if len(claims) != 1:
                        raise ValueError("Rank cell is ambiguous")
                    ranked.append(
                        (
                            (-claims[0]["value"] if q.direction == "higher" else claims[0]["value"]),
                            claims[0]["id"],
                            rid,
                        )
                    )
            outer["sort_work"] = len(ranked) * math.log2(q.k + 1)
            row_ids = [rid for _, _, rid in sorted(ranked)[: q.k]]
        output_columns = list(q.columns)
        if q.operation == "rank" and q.rank_axis == "columns":
            ranked = []
            for cid in q.columns:
                claims = cells[cid, row_ids[0]]
                if claims:
                    if len(claims) != 1:
                        raise ValueError("Rank cell is ambiguous")
                    ranked.append(
                        ((-claims[0]["value"] if q.direction == "higher" else claims[0]["value"]), cid)
                    )
            outer["sort_work"] = len(ranked) * math.log2(q.k + 1)
            output_columns = [cid for _, cid in sorted(ranked)[: q.k]]
        output = []
        for rid in row_ids:
            projected = {}
            for cid in output_columns:
                claims = sorted(cells[cid, rid], key=lambda o: o["id"])
                projected[cid] = dict(
                    status="observed"
                    if len(claims) == 1
                    else "missing_stored_claim"
                    if not claims
                    else "ambiguous_multiple_claims",
                    claims=claims,
                )
                outer["joined_cells"] += 1
            output.append(dict(row=self.catalog.rows[rid], cells=projected))
        answer = None
        if q.operation == "difference":
            outer["arithmetic"] += 1
            operands = [cells[c.column_id, c.row_id] for c in (q.left, q.right)]
            answer = dict(value=None, arithmetic_status="undefined_missing_operand")
            if any(len(claims) > 1 for claims in operands):
                raise ValueError("Difference operand has multiple claims; an explicit aggregate is required")
            if all(operands):
                left, right = [
                    Fraction(Decimal(claims[0]["raw_value"]))
                    * Fraction(Decimal(claims[0]["normalization_factor"]))
                    for claims in operands
                ]
                if q.difference_mode == "relative_percent" and not right:
                    answer["arithmetic_status"] = "undefined_zero_reference"
                else:
                    value = left - right if q.difference_mode == "absolute" else 100 * (left - right) / right
                    _assign_number(answer, value)
                    answer["arithmetic_status"] = "defined"
            unit = self.catalog.columns[q.left.column_id]["unit"]
            answer["unit"] = (
                "relative_percent"
                if q.difference_mode == "relative_percent"
                else "percentage_points"
                if unit == "percent"
                else unit
            )
        child_ms = sum(r["elapsed_ms"] for r in results)
        selected_population = set(q.rows) if q.rows is not None else available
        missing_rank_rows, missing_rank_columns = [], []
        if q.operation == "rank":
            if q.rank_axis == "rows":
                missing_rank_rows = sorted(
                    rid
                    for rid in selected_population
                    if not any(self.catalog.included(m, q) for m in self.catalog.cells[q.rank_column, rid])
                )
            else:
                missing_rank_columns = [
                    cid
                    for cid in q.columns
                    if not any(self.catalog.included(m, q) for m in self.catalog.cells[cid, q.rows[0]])
                ]
        elapsed = (perf_counter() - start) * 1000
        return dict(
            protocol=SOURCE_TABLE_PROTOCOL,
            strategy=candidate["strategy"],
            query_hash=hashlib.sha256(dumps(q.model_dump())).hexdigest(),
            generation=self.catalog.generation,
            columns=[self.catalog.columns[c] for c in output_columns],
            rows=output,
            answer=answer,
            child_executions=results,
            outer_work=outer,
            child_elapsed_ms=child_ms,
            outer_elapsed_ms=max(0, elapsed - child_ms),
            elapsed_ms=elapsed,
            complete_stored_execution=True,
            source_complete=None,
            has_more_rows=q.operation == "select" and len(selected_population) > len(row_ids),
            missing_rank_rows=missing_rank_rows,
            missing_rank_columns=missing_rank_columns,
            qualification="Exact composition over stored claims and literal printed row fields in the declared source tables. Missing stored claims remain missing; ambiguous cells are never overwritten. Extraction completeness, row interpretation and experimental equivalence remain unverified.",
        )

    def run(self, store, query, *, compare=False):
        start = perf_counter()
        explain = self.choose(store, query)
        selected = next(c for c in explain["candidates"] if c["strategy"] == explain["selected"])
        result = self.execute(store, query, selected)
        elapsed = (perf_counter() - start) * 1000
        alternatives = {}
        if compare:
            signature = dumps({k: result[k] for k in ("rows", "answer")})
            for candidate in explain["candidates"]:
                other = result if candidate is selected else self.execute(store, query, candidate)
                if dumps({k: other[k] for k in ("rows", "answer")}) != signature:
                    raise RuntimeError("Source-table physical strategies disagree")
                alternatives[candidate["strategy"]] = other
        return dict(explain=explain, execution=result, request_ms=elapsed, alternatives=alternatives)
