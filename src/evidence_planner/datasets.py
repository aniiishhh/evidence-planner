"""Fixture adapter and seeded connected mock observations; never published claims."""

import json
import random
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from .models import Observation


def pilot(path="data/pilot/fixture.json"):
    source = json.loads(Path(path).read_text())
    tables = source["tables"]
    configs = {r["id"]: r for r in tables["method_configuration"]}
    contexts = {r["id"]: r for r in tables["evaluation_context"]}
    metrics = {r["id"]: r for r in tables["metric"]}
    rows = []
    for r in tables["observation"]:
        c, ctx = configs[r["configuration_id"]], contexts[r["context_id"]]
        rows.append(
            Observation(
                id=r["id"],
                paper_id=ctx["paper_id"],
                configuration_id=c["id"],
                reporting_group=r["context_id"],
                benchmark_id=ctx["benchmark_id"],
                metric_id=r["metric_id"],
                value=float(r["normalized_value"]),
                raw_value=r["raw_value"],
                raw_unit=r["raw_unit"],
                unit=metrics[r["metric_id"]]["normalized_unit"],
                normalization_factor=r["normalization_factor"],
                printed_decimal_places=r["printed_decimal_places"],
                evidence_id=r["evidence_id"],
                agent_kind=c["agent_kind"],
                origin=r["source_origin"],
                conflict=r["conflict_group"] is not None,
                conflict_group=r["conflict_group"],
                result_identity=f"conflict:{r['conflict_group']}" if r["conflict_group"] else r["id"],
                result_identity_status="unresolved_repeated_source_claim"
                if r["conflict_group"]
                else "source_claim_only",
                annotation_status=source["annotation_status"],
            )
        )
    entities = dict(tables)
    entities["reporting_group"] = [dict(r, original_kind="source_local_reporting") for r in contexts.values()]
    entities["comparison_scope"] = []  # Missing controls remain unknown.
    return rows, entities


def synthetic(seed=510, n=50000):
    """Five declared correlation regimes, 4 measurements x 5 runs/config.

    Configuration fan-out, shared methods/models, verified *synthetic* protocols,
    source claims/evidence, unknown metadata and conflicts are represented. Scores
    have a latent method effect plus model/modality/run noise. The correlation of
    vision with performance is intentionally controlled for planner experiments.
    """
    if n % 100 or n < 1000:
        raise ValueError("Synthetic size must be a multiple of 100 and at least 1000")
    rng = random.Random(seed)
    entities = defaultdict(list)
    entities["benchmark"] = [{"id": "mock-browser", "name": "Synthetic browser tasks", "synthetic": True}]
    metrics = [
        ("success", "percent", "higher"),
        ("latency", "seconds", "lower"),
        ("tokens", "tokens", "lower"),
        ("cost", "usd", "lower"),
    ]
    entities["metric"] = [{"id": m, "unit": u, "direction": d} for m, u, d in metrics]
    regimes = ["frequent-top", "rare-bottom", "rare-top", "uniform", "frequent-bottom"]
    count = n // 100
    rows = []
    for mid in range(40):
        entities["method"].append(
            {
                "id": f"mock-method-{mid}",
                "name": f"Synthetic method {mid}",
                "synthetic": True,
                "family": ["reactive", "hierarchical", "search", "memory"][mid % 4],
            }
        )
    for model in range(6):
        entities["model"].append(
            {"id": f"mock-model-{model}", "synthetic": True, "parameters_b": [7, 14, 32, 70, 110, 235][model]}
        )
    for gi, regime in enumerate(regimes):
        scope = f"mock-{gi}"
        entities["paper"].append(
            {
                "id": scope,
                "title": f"Controlled synthetic study: {regime}",
                "synthetic": True,
                "pdf_path": None,
            }
        )
        entities["reporting_group"].append({"id": scope, "paper_id": scope, "synthetic": True})
        entities["comparison_scope"].append(
            {
                "id": scope,
                "benchmark_id": "mock-browser",
                "task_set_id": f"mock-tasks-{gi}",
                "evaluator_revision": "mock-evaluator-v1",
                "protocol_id": "mock-controlled-v1",
                "verified": True,
                "synthetic": True,
            }
        )
        for ci in range(count):
            cfg = f"{scope}-c{ci:05}"
            skill = (ci + rng.random()) / count
            if regime == "frequent-top":
                vision = skill > 0.25
            elif regime == "rare-bottom":
                vision = skill < 0.025
            elif regime == "rare-top":
                vision = skill > 0.975
            elif regime == "frequent-bottom":
                vision = skill < 0.75
            else:
                vision = rng.random() < 0.22
            modality = "vision" if vision else "text"
            if rng.random() < 0.01:
                modality = None
            hierarchical = ci % 4 == 1
            model = ci % 6
            entities["method_configuration"].append(
                {
                    "id": cfg,
                    "method_id": f"mock-method-{ci % 40}",
                    "model_id": f"mock-model-{model}",
                    "synthetic": True,
                    "modality": modality,
                    "settings": {"max_steps": 30, "temperature": 0.1, "memory": ci % 3 == 0},
                    "semantic_truth": {"hierarchical": hierarchical},
                    "description": f"A {'hierarchical planner delegates subtasks to a browser executor' if hierarchical else 'reactive agent directly selects the next browser action'}. "
                    f"{'Screenshot and DOM' if vision else 'DOM text'} input; model family {model}, method {ci % 40}. "
                    f"{'Persistent task memory' if ci % 3 == 0 else 'No persistent memory'}.",
                }
            )
            for run in range(5):
                evidence = f"{cfg}-run{run}"
                entities["evidence"].append(
                    {
                        "id": evidence,
                        "paper_id": scope,
                        "synthetic": True,
                        "run_seed": run,
                        "source_kind": "generated_observation",
                        "page": None,
                        "generation": f"mock-v2-seed{seed}",
                        "regime": regime,
                        "run_id": evidence,
                    }
                )
                # Skill/score association is deliberate; source numbers are never overwritten.
                entities["experiment_run"].append(
                    {
                        "id": evidence,
                        "configuration_id": cfg,
                        "comparison_scope": scope,
                        "seed": run,
                        "aggregation": "generated_reported_metrics",
                        "synthetic": True,
                    }
                )
                success = round(max(0, min(100, 5 + 90 * skill + rng.gauss(0, 0.35))), 2)
                latency = round(40 + 180 * skill + rng.uniform(0, 20), 2)
                tokens = round(2000 + latency * (30 + model * 3) + rng.uniform(0, 500))
                cost = round(tokens * (1 + model) / 1_000_000, 6)
                for (metric, unit, _), value in zip(metrics, (success, latency, tokens, cost)):
                    oid = f"{evidence}-{metric}"
                    raw_value, raw_unit, factor = str(value), unit, "1"
                    if metric == "success" and run % 3 == 0:
                        raw_value, raw_unit, factor = str(Decimal(str(value)) / 100), "ratio", "100"
                    elif metric == "latency" and run % 3 == 1:
                        raw_value, raw_unit, factor = str(Decimal(str(value)) * 1000), "milliseconds", "0.001"
                    rows.append(
                        Observation(
                            id=oid,
                            paper_id=scope,
                            configuration_id=cfg,
                            reporting_group=scope,
                            comparison_scope=scope,
                            benchmark_id="mock-browser",
                            metric_id=metric,
                            value=value,
                            raw_value=raw_value,
                            raw_unit=raw_unit,
                            unit=unit,
                            normalization_factor=factor,
                            printed_decimal_places=len(raw_value.partition(".")[2]),
                            evidence_id=evidence,
                            modality=modality,
                            origin="generated",
                            conflict=False,
                            synthetic=True,
                            result_identity=oid,
                            result_identity_status="generated_reported_result",
                            annotation_status="generator_truth",
                        )
                    )
    # Controlled conflicting reports for one underlying run, never independent runs mislabeled as conflicts.
    # Keep exactly n source claims: a small number of second-run success claims
    # are replaced by conflicting prose reports about the first run.
    for start in range(0, len(rows), 20):
        if start != 0 and rng.random() >= 0.01:
            continue
        first, second = rows[start], rows[start + 4]
        conflict_id = f"conflict-{first.configuration_id}"
        repeated_evidence = f"{conflict_id}-prose"
        entities["source_conflict"].append(
            {
                "id": conflict_id,
                "resolution_status": "unresolved",
                "description": "Controlled inconsistent printed claims about the same generated result",
            }
        )
        entities["evidence"].append(
            {
                "id": repeated_evidence,
                "paper_id": first.paper_id,
                "synthetic": True,
                "source_kind": "generated_conflicting_prose",
                "reported_run_seed": 0,
            }
        )
        for old, index in ((first, start), (second, start + 4)):
            updates = {
                "conflict": True,
                "conflict_group": conflict_id,
                "result_identity": first.id,
                "result_identity_status": "generated_conflicting_source_reports",
            }
            if index == start + 4:
                updates["evidence_id"] = repeated_evidence
                if second.value == first.value:
                    value = round(max(0, first.value - 1) if first.value > 0 else 1, 2)
                    updates.update(
                        value=value,
                        raw_value=str(value),
                        raw_unit=second.unit,
                        normalization_factor="1",
                        printed_decimal_places=len(str(value).partition(".")[2]),
                    )
            rows[index] = Observation.model_validate(dict(old.model_dump(), **updates))
            entities["conflict_member"].append({"conflict_id": conflict_id, "observation_id": old.id})
    assert len(rows) == n
    return rows, dict(entities)


def save_dataset(path, rows, entities):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"schema": "engine-v2", "observations": [r.model_dump() for r in rows], "entities": entities},
            indent=2,
        )
        + "\n"
    )


def load_dataset(path):
    raw = json.loads(Path(path).read_text())
    return [Observation.model_validate(r) for r in raw["observations"]], raw["entities"]
