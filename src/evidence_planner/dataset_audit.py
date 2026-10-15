"""Descriptive schema/distribution audits and nested controlled scale datasets."""

import math
import random
import statistics
from collections import Counter, defaultdict

from .models import Observation
from .storage import dumps


def distribution(values):
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "min": ordered[0] if ordered else None,
        "median": statistics.median(ordered) if ordered else None,
        "p95": ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else None,
        "max": ordered[-1] if ordered else None,
    }


def audit(rows, entities):
    rows = [Observation.model_validate(r.model_dump()) for r in rows]
    ids = [r.id for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate observation IDs")
    records = {
        kind: {record["id"]: record for record in values if "id" in record}
        for kind, values in entities.items()
    }
    for kind, values in entities.items():
        with_ids = [r for r in values if "id" in r]
        if len(with_ids) != len(records[kind]):
            raise ValueError(f"Duplicate {kind} identities")
    if len({r.synthetic for r in rows}) > 1:
        raise ValueError("Real and mock observations cannot mix in a normal generation")
    configs = records.get("method_configuration", {})
    for row in rows:
        for kind, key in [
            ("paper", row.paper_id),
            ("method_configuration", row.configuration_id),
            ("metric", row.metric_id),
            ("evidence", row.evidence_id),
            ("benchmark", row.benchmark_id),
            ("reporting_group", row.reporting_group),
        ]:
            if key not in records.get(kind, {}):
                raise ValueError(f"Dangling {kind}: {key}")
        if bool(records["paper"][row.paper_id].get("synthetic", False)) != row.synthetic:
            raise ValueError("Paper/source namespace mismatch")
        if records["evidence"][row.evidence_id]["paper_id"] != row.paper_id:
            raise ValueError("Evidence belongs to a different source paper")
        if row.comparison_scope:
            scope = records.get("comparison_scope", {}).get(row.comparison_scope)
            if not scope or scope["benchmark_id"] != row.benchmark_id:
                raise ValueError("Dangling or mismatched comparison scope")
        if row.conflict_group and row.conflict_group not in records.get("source_conflict", {}):
            raise ValueError("Dangling conflict group")
    for cfg in configs.values():
        if cfg["method_id"] not in records.get("method", {}):
            raise ValueError("Dangling method reference")
        if cfg.get("model_id") and cfg["model_id"] not in records.get("model", {}):
            raise ValueError("Dangling model reference")
        if cfg.get("paper_id") and cfg["paper_id"] not in records.get("paper", {}):
            raise ValueError("Dangling configuration paper")
    for kind in ("reporting_group", "evaluation_context", "experiment_run"):
        for record in records.get(kind, {}).values():
            for field, target in (
                ("paper_id", "paper"),
                ("benchmark_id", "benchmark"),
                ("comparison_scope", "comparison_scope"),
                ("configuration_id", "method_configuration"),
            ):
                if record.get(field) and record[field] not in records.get(target, {}):
                    raise ValueError(f"Dangling {kind}.{field}")
    for evidence in records.get("evidence", {}).values():
        if evidence.get("run_id") and evidence["run_id"] not in records.get("experiment_run", {}):
            raise ValueError("Dangling evidence run")
    pairs = defaultdict(list)
    for row in rows:
        if row.conflict_group:
            pairs[row.conflict_group].append(row)
    for group, members in pairs.items():
        if (
            len(members) < 2
            or len({r.result_identity for r in members}) != 1
            or len({r.value for r in members}) < 2
        ):
            raise ValueError(f"Conflict does not represent inconsistent reports of one result: {group}")
        membership = {
            m["observation_id"] for m in entities.get("conflict_member", []) if m["conflict_id"] == group
        }
        if membership != {r.id for r in members}:
            raise ValueError("Conflict membership is incomplete")
    by_cfg = Counter(r.configuration_id for r in rows)
    by_paper = Counter(r.paper_id for r in rows)
    by_evidence = Counter(r.evidence_id for r in rows)
    by_method = Counter(c["method_id"] for c in configs.values())
    by_group = defaultdict(list)
    for row in rows:
        if row.metric_id == "success":
            by_group[row.reporting_group].append(row)
    regimes = []
    for scope, values in sorted(by_group.items()):
        known = [r for r in values if r.modality in ("vision", "text")]
        vision = [1.0 if r.modality == "vision" else 0.0 for r in known]
        scores = [r.value for r in known]
        correlation = None
        if len(known) > 1 and len(set(vision)) > 1 and len(set(scores)) > 1:
            correlation = statistics.correlation(vision, scores)
        ordered = sorted(known, key=lambda r: (-r.value, r.id))
        quarter = max(1, len(ordered) // 4)
        regimes.append(
            {
                "scope": scope,
                "observations": len(values),
                "vision_fraction": sum(vision) / len(vision) if vision else None,
                "vision_score_pearson": correlation,
                "top_quartile_vision_fraction": sum(r.modality == "vision" for r in ordered[:quarter])
                / len(ordered[:quarter])
                if ordered
                else None,
                "bottom_quartile_vision_fraction": sum(r.modality == "vision" for r in ordered[-quarter:])
                / len(ordered[-quarter:])
                if ordered
                else None,
                "missing_modality": sum(r.modality is None for r in values),
            }
        )
    input_descriptions = [c.get("description") for c in configs.values() if c.get("description")]
    identities = {r.result_identity for r in rows if r.result_identity is not None}
    return {
        "observations": len(rows),
        "entities": {k: len(v) for k, v in entities.items()},
        "papers_with_observations": len(by_paper),
        "metric_counts": dict(Counter(r.metric_id for r in rows)),
        "raw_units": dict(Counter(r.raw_unit for r in rows)),
        "normalization_pairs": dict(Counter(f"{r.raw_unit}→{r.unit}" for r in rows)),
        "printed_decimal_places": dict(Counter(r.printed_decimal_places for r in rows)),
        "missing_modality": sum(r.modality is None for r in rows),
        "conflict_groups": len(pairs),
        "conflicting_claims": sum(len(v) for v in pairs.values()),
        "known_result_identities": len(identities),
        "observations_per_configuration": distribution(by_cfg.values()),
        "observations_per_paper": distribution(by_paper.values()),
        "observations_per_evidence": distribution(by_evidence.values()),
        "configurations_per_method": distribution(by_method.values()),
        "unique_configuration_descriptions": len(set(input_descriptions)),
        "description_records": len(input_descriptions),
        "success_filter_regimes": regimes,
        "serialized_observation_bytes": sum(len(dumps(r.model_dump())) for r in rows),
        "qualification": "Descriptive stored-data audit. Controlled correlations and generator truth do not establish similarity to a random real-paper population.",
    }


def nested_controlled_subset(rows, entities, size, *, ordering_seed=20261015):
    """Filter one complete controlled generation, preserving every retained byte.

    Round-robin scope selection and fixed shuffled configuration IDs give nested
    sizes without querying result values. Complete twenty-claim configuration
    blocks preserve paired conflicts, all runs and the metric fan-out.
    """
    if not rows or not all(r.synthetic for r in rows):
        raise ValueError("This adapter is for controlled synthetic generations only")
    if size < 100 or size % 100 or size > len(rows):
        raise ValueError("Controlled nested size must be a multiple of 100 within the base generation")
    by_config = defaultdict(list)
    for row in rows:
        by_config[row.configuration_id].append(row)
    if any(len(v) != 20 for v in by_config.values()):
        raise ValueError("Expected complete twenty-claim controlled configurations")
    by_scope = defaultdict(list)
    for cfg, values in by_config.items():
        scopes = {v.comparison_scope for v in values}
        if len(scopes) != 1 or None in scopes:
            raise ValueError("Controlled configuration has inconsistent comparison membership")
        by_scope[next(iter(scopes))].append(cfg)
    if len(by_scope) != 5:
        raise ValueError("Expected five declared controlled scopes")
    for i, scope in enumerate(sorted(by_scope)):
        by_scope[scope].sort()
        random.Random(ordering_seed + i).shuffle(by_scope[scope])
    order = []
    for i in range(max(map(len, by_scope.values()))):
        for scope in sorted(by_scope):
            if i < len(by_scope[scope]):
                order.append(by_scope[scope][i])
    selected = set(order[: size // 20])
    subset = [r for r in rows if r.configuration_id in selected]
    need = {
        "method_configuration": selected,
        "paper": {r.paper_id for r in subset},
        "metric": {r.metric_id for r in subset},
        "benchmark": {r.benchmark_id for r in subset},
        "reporting_group": {r.reporting_group for r in subset},
        "comparison_scope": {r.comparison_scope for r in subset if r.comparison_scope},
        "evidence": {r.evidence_id for r in subset},
        "source_conflict": {r.conflict_group for r in subset if r.conflict_group},
    }
    configs = [c for c in entities["method_configuration"] if c["id"] in selected]
    need["method"] = {c["method_id"] for c in configs}
    need["model"] = {c["model_id"] for c in configs if c.get("model_id")}
    need["evaluation_context"] = need["reporting_group"]
    allowed = set(need) | {"conflict_member", "experiment_run"}
    if set(entities) - allowed:
        raise ValueError(f"Unsupported controlled entities: {set(entities) - allowed}")
    subset_entities = {
        kind: [r for r in records if r.get("id") in need[kind]]
        for kind, records in entities.items()
        if kind in need
    }
    if "conflict_member" in entities:
        row_ids = {r.id for r in subset}
        subset_entities["conflict_member"] = [
            r
            for r in entities["conflict_member"]
            if r["conflict_id"] in need["source_conflict"] and r["observation_id"] in row_ids
        ]
    if "experiment_run" in entities:
        subset_entities["experiment_run"] = [
            r for r in entities["experiment_run"] if r["configuration_id"] in selected
        ]
    if len(subset) != size:
        raise ValueError("Nested selection failed the exact observation-count contract")
    audit(subset, subset_entities)
    return subset, subset_entities
