"""Frozen metadata-only workload compilation and independent SQLite references."""

import hashlib
import math
import random
import sqlite3
import statistics
from collections import Counter, defaultdict

from .engine import HYBRID_FEATURES, hybrid_features
from .models import Query
from .storage import dumps


def compile_workload(rows, *, track, role, protocol):
    if role not in ("calibration", "evaluation") or track not in protocol["data_tracks"]:
        raise ValueError("Unknown protocol split or track")
    seed = protocol[f"{role}_seed"]
    populations = defaultdict(list)
    for row in rows:
        populations[(row.comparison_scope, row.metric_id)].append(row)
    if any(scope is None for scope, _ in populations):
        raise ValueError("Evaluation requires verified synthetic comparison scopes")
    if track == "controlled":
        selected = sorted(p for p in populations if p[1] == "success")
    else:
        ranked = sorted(
            (p for p in populations if p[1] == "success"), key=lambda p: (-len(populations[p]), p)
        )
        others = sorted(set(populations) - set(ranked[:3]))
        selected = ranked[:3] + random.Random(seed + len(rows)).sample(others, min(3, len(others)))
    requests = []
    templates = protocol[f"{role}_templates"]
    for scope, metric in selected:
        values = sorted(populations[(scope, metric)], key=lambda r: (r.configuration_id, r.paper_id, r.id))
        anchor = next((r for r in values if r.modality in ("vision", "text")), None)
        for template in templates:
            fields = template["filters"]
            if any(f in fields for f in ("configuration_id", "paper_id")) and anchor is None:
                # An unavailable anchor is recorded as unsupported, not fabricated.
                raise ValueError("A frozen point-filter template has no known-modality anchor")
            filters = {}
            for field in fields:
                filters[field] = (
                    getattr(anchor, field)
                    if field in ("configuration_id", "paper_id")
                    else anchor.modality
                    if field == "modality" and "configuration_id" in fields
                    else "vision"
                    if field == "modality"
                    else "machine"
                )
            operation = template["operation"]
            aggregates = protocol["aggregate_functions"] if operation == "aggregate" else ["count"]
            ks = protocol[f"{role}_k"] if operation == "topk" else [5]
            directions = protocol["directions"] if operation == "topk" else ["higher"]
            for aggregate in aggregates:
                for k in ks:
                    for direction in directions:
                        agg_metric = "latency" if track == "controlled" else metric
                        query = Query(
                            comparison_scope=scope,
                            metric_id=agg_metric if operation == "aggregate" else metric,
                            filters=filters,
                            operation=operation,
                            aggregate=aggregate,
                            k=k,
                            direction=direction,
                        )
                        for family in template["families"]:
                            body = {
                                "track": track,
                                "role": role,
                                "size": len(rows),
                                "template": template["id"],
                                "family": family,
                                "query": query.model_dump(),
                            }
                            body["id"] = hashlib.sha256(dumps(body)).hexdigest()[:20]
                            requests.append(body)
    random.Random(seed + len(rows) + (1 if track == "controlled" else 2)).shuffle(requests)
    return requests


class SQLReference:
    def __init__(self, rows, entities):
        self.db = sqlite3.connect(":memory:")
        self.db.execute(
            "create table claims(id text primary key, scope text, metric text, value real, conflict int, modality text, agent_kind text, paper_id text, configuration_id text, benchmark_id text, origin text)"
        )
        self.db.executemany(
            "insert into claims values(?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    r.id,
                    r.comparison_scope,
                    r.metric_id,
                    r.value,
                    int(r.conflict),
                    r.modality,
                    r.agent_kind,
                    r.paper_id,
                    r.configuration_id,
                    r.benchmark_id,
                    r.origin,
                )
                for r in rows
            ],
        )
        self.db.execute("create table labels(configuration_id text primary key, decision integer)")
        self.db.executemany(
            "insert into labels values(?,?)",
            [(c["id"], c["semantic_truth"]["hierarchical"]) for c in entities["method_configuration"]],
        )
        self.db.execute("create index populations on claims(scope,metric)")

    def close(self):
        self.db.close()

    def answer(self, query, *, hybrid=False):
        filters = {"scope": query.comparison_scope, "metric": query.metric_id, **query.filters}
        allowed = {
            "scope",
            "metric",
            "agent_kind",
            "modality",
            "configuration_id",
            "paper_id",
            "benchmark_id",
            "origin",
        }
        if set(filters) - allowed:
            raise ValueError("Unknown SQL reference field")
        where = " and ".join(f"{key}=?" for key in filters)
        parameters = list(filters.values())
        if not query.include_conflicts:
            where += " and conflict=0"
        order = "desc" if query.direction == "higher" else "asc"
        if hybrid:
            cursor = self.db.execute(
                f"select id,configuration_id from claims join labels using(configuration_id) where {where} and decision=1 order by value {order},id",
                parameters,
            )
            seen, result = set(), []
            for oid, cfg in cursor:
                if cfg in seen:
                    continue
                result.append(oid)
                seen.add(cfg)
                if len(result) == query.k:
                    break
            return result
        if query.operation == "topk":
            return [
                r[0]
                for r in self.db.execute(
                    f"select id from claims where {where} order by value {order},id limit ?",
                    [*parameters, query.k],
                )
            ]
        op = {"mean": "avg"}.get(query.aggregate, query.aggregate)
        value = self.db.execute(f"select {op}(value) from claims where {where}", parameters).fetchone()[0]
        return 0.0 if value is None and query.aggregate == "sum" else value


def check_execution(execution, expected, query, *, hybrid=False):
    actual = execution["ids"] if hybrid or query.operation == "topk" else execution["value"]
    equivalent = (
        math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-7)
        if isinstance(expected, (float, int)) and actual is not None
        else actual == expected
    )
    if not equivalent:
        raise RuntimeError(
            f"Independent SQL disagreement for {execution['plan']}: expected {expected}, got {actual}"
        )


def fit_hybrid(samples):
    import numpy as np
    from scipy.optimize import nnls

    x = np.asarray([hybrid_features(s["work"], s["k"]) for s in samples], dtype="float64")
    scale = np.maximum(np.linalg.norm(x, axis=0), 1e-12)
    weights, _ = nnls(x / scale, np.asarray([s["elapsed_ms"] for s in samples]))
    return {"feature_names": list(HYBRID_FEATURES), "weights_ms": (weights / scale).tolist()}


def latency_summary(values):
    values = sorted(values)
    return {
        "median": statistics.median(values),
        "p95": values[max(0, math.ceil(0.95 * len(values)) - 1)],
        "min": values[0],
        "max": values[-1],
    }


def stratum_summary(cases):
    common = set.intersection(*(set(c["timings_ms"]) for c in cases))
    fixed = {p: sum(c["median_ms"][p] for c in cases) for p in sorted(common)}
    chosen_counts = Counter(c["selected"] for c in cases)
    regrets = [c["median_ms"][c["selected"]] / max(1e-9, min(c["median_ms"].values())) for c in cases]
    return {
        "queries": len(cases),
        "fixed_execution_totals_ms": fixed,
        "fixed_with_hydration_totals_ms": {
            p: total + sum(c["hydration_ms"]["median"] for c in cases) for p, total in fixed.items()
        },
        "best_fixed": min(fixed, key=fixed.get),
        "planner_total_ms": sum(c["selected_total_ms"]["median"] for c in cases),
        "planning_ms": sum(c["planning_ms"]["median"] for c in cases),
        "hydration_ms": sum(c["hydration_ms"]["median"] for c in cases),
        "oracle_execution_ms": sum(min(c["median_ms"].values()) for c in cases),
        "oracle_with_hydration_ms": sum(
            min(c["median_ms"].values()) + c["hydration_ms"]["median"] for c in cases
        ),
        "rule_total_ms": sum(c["rule_total_ms"]["median"] for c in cases),
        "regret": latency_summary(regrets),
        "selected_counts": dict(chosen_counts),
        "within_10_percent_of_oracle": sum(
            c["median_ms"][c["selected"]] <= 1.1 * min(c["median_ms"].values()) for c in cases
        ),
        "qualification": "Medians over five warm repetitions; planning/hydration included in planner total. Fixed/oracle execution totals exclude planning and hydration and are separately labeled.",
    }
