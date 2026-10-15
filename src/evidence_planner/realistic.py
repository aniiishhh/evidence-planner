"""Development-source-shaped fictional observations, separate from stress regimes.

Empirical paper/configuration/context fan-out, metrics, units and precision are
bootstrapped jointly. Behavior, latent effects, missing labels and repeated
reports are explicit simulation assumptions, never fitted semantic prevalence.
"""

import hashlib
import itertools
import random
from collections import Counter, defaultdict
from decimal import Decimal

from .dataset_audit import audit
from .models import Observation
from .storage import dumps

PROTOCOL = "source_shaped_mock_v1"
ASSUMPTIONS = {
    "configuration_effect_relative_sd": 0.04,
    "claim_noise_relative_sd": 0.045,
    "missing_modality_probability": 0.08,
    "duplicate_report_probability": 0.02,
    "conflicting_report_probability": 0.01,
    "behavior_distribution": "uniform over 384 declared fictional descriptions; not estimated from papers",
    "source_shape": "joint bootstrap of accepted development-paper claims; selection-biased extraction subset",
    "value_model": "empirical source value plus shared configuration effect and claim noise; preserve raw units/precision",
    "comparison_controls": "fictional shared benchmark/cohort task sets, 30-step budget, evaluator v1; not inferred real-source equivalence",
}


def fit_profile(rows, entities):
    papers = {p["id"]: p for p in entities["paper"]}
    if any(r.synthetic for r in rows):
        raise ValueError("A source-informed profile cannot be fitted from mock observations")
    if any(papers[r.paper_id].get("split") not in ("development", "evaluation") for r in rows):
        raise ValueError("All source papers require explicit development/evaluation membership")
    selected = [r for r in rows if papers[r.paper_id]["split"] == "development"]
    if not selected:
        raise ValueError("No accepted development observations available")
    by_paper = defaultdict(list)
    for row in selected:
        by_paper[row.paper_id].append(row.model_dump())
    profile = {
        "protocol": PROTOCOL,
        "source_papers": sorted(by_paper),
        "source_observations": len(selected),
        "excluded_evaluation_observations": sum(papers[r.paper_id]["split"] == "evaluation" for r in rows),
        "metric_counts": dict(Counter(r.metric_id for r in selected)),
        "raw_unit_counts": dict(Counter(r.raw_unit for r in selected)),
        "precision_counts": dict(Counter(r.printed_decimal_places for r in selected)),
        "paper_templates": [
            {"paper_id": pid, "claims": sorted(claims, key=lambda r: r["id"])}
            for pid, claims in sorted(by_paper.items())
        ],
        "assumptions": ASSUMPTIONS,
        "qualification": "Accepted development-source shapes only, not a representative population model. Evaluation measurements never fit the generator. All generated results are fictional.",
    }
    profile["sha256"] = hashlib.sha256(dumps(profile)).hexdigest()
    return profile


def verify_profile(profile):
    payload = {k: v for k, v in profile.items() if k != "sha256"}
    if profile.get("protocol") != PROTOCOL or hashlib.sha256(dumps(payload)).hexdigest() != profile["sha256"]:
        raise ValueError("Source profile protocol/hash mismatch")
    if profile["assumptions"] != ASSUMPTIONS:
        raise ValueError("Simulation assumptions differ from the fitted profile")


def descriptions():
    planners = [
        ("hierarchical", True, "A high-level planner delegates subtasks to a separate action executor."),
        (
            "stacked",
            True,
            "Nested task policies decompose a browser goal before an executor chooses actions.",
        ),
        (
            "reactive",
            False,
            "A single reactive controller chooses the next action directly without subtask decomposition.",
        ),
        (
            "search",
            False,
            "A flat beam search compares candidate action sequences without a planner-executor hierarchy.",
        ),
        (
            "reflexive",
            False,
            "A single controller revises failed actions using an error critique; it has no separate task planner.",
        ),
        (
            "scripted",
            False,
            "A fixed action policy follows a retrieved script without hierarchical task decomposition.",
        ),
        (
            "unspecified-a",
            None,
            "The available method description leaves the organization of planning and execution unspecified.",
        ),
        (
            "unspecified-b",
            None,
            "The report describes browser actions but does not establish whether a separate subtask planner exists.",
        ),
    ]
    memories = [
        ("episodic", "An episodic store retrieves traces from earlier tasks."),
        ("working", "A bounded working memory retains facts only during the current task."),
        ("summary", "A rolling summary compresses the current action history."),
        ("stateless", "The controller receives the current observation without persistent task memory."),
    ]
    inputs = [
        ("vision", "Screenshot regions and DOM text provide multimodal observations."),
        ("vision", "Rendered page images and element coordinates provide visual observations."),
        ("text", "An accessibility tree supplies text observations; screenshots are not used."),
        ("text", "Serialized DOM text supplies observations; the policy receives no page images."),
    ]
    tools = [
        ("retrieval", "A skill library retrieves reusable browser routines."),
        ("direct", "The controller issues primitive click, type and navigation actions."),
        ("validation", "An action validator checks the page state before committing a browser command."),
    ]
    result = []
    for i, (planner, memory, observation, tool) in enumerate(
        itertools.product(planners, memories, inputs, tools)
    ):
        result.append(
            {
                "id": f"behavior-{i:03}",
                "family": planner[0],
                "hierarchical": planner[1],
                "memory": memory[0],
                "modality": observation[0],
                "tools": tool[0],
                "description": "Fictional method. "
                + " ".join([planner[2], memory[1], observation[1], tool[1]]),
            }
        )
    return result


def prune_entities(rows, entities):
    """Retain source claims and the transitive entity closure they actually use."""
    need = {
        "paper": {r.paper_id for r in rows},
        "method_configuration": {r.configuration_id for r in rows},
        "metric": {r.metric_id for r in rows},
        "benchmark": {r.benchmark_id for r in rows},
        "reporting_group": {r.reporting_group for r in rows},
        "comparison_scope": {r.comparison_scope for r in rows if r.comparison_scope},
        "evaluation_context": {r.reporting_group for r in rows},
        "evidence": {r.evidence_id for r in rows},
        "source_conflict": {r.conflict_group for r in rows if r.conflict_group},
    }
    configs = [c for c in entities["method_configuration"] if c["id"] in need["method_configuration"]]
    need["method"] = {c["method_id"] for c in configs}
    need["model"] = {c["model_id"] for c in configs if c.get("model_id")}
    selected = {kind: [r for r in entities.get(kind, []) if r.get("id") in ids] for kind, ids in need.items()}
    row_ids = {r.id for r in rows}
    selected["conflict_member"] = [
        r for r in entities.get("conflict_member", []) if r["observation_id"] in row_ids
    ]
    evidence = selected["evidence"]
    runs = {e["run_id"] for e in evidence}
    selected["experiment_run"] = [r for r in entities["experiment_run"] if r["id"] in runs]
    return selected


def nested_subset(rows, entities, size):
    if size < 1000 or size % 1000 or size > len(rows) or not all(r.synthetic for r in rows):
        raise ValueError("Source-shaped nested sizes must be multiples of 1K within a mock generation")
    selected = rows[:size]
    related = prune_entities(selected, entities)
    audit(selected, related)
    return selected, related


def generate(profile, *, seed=510, n=50000):
    verify_profile(profile)
    if n < 1000 or n % 1000:
        raise ValueError("Source-shaped size must be a multiple of 1000")
    rng = random.Random(seed)
    ns = f"sim-{seed}"
    entities = defaultdict(list)
    rows = []
    behaviors = descriptions()
    templates = profile["paper_templates"]
    metrics = {}
    for paper in templates:
        for claim in paper["claims"]:
            metrics[claim["metric_id"]] = claim["unit"]
    entities["metric"] = [
        {"id": m, "unit": u, "direction": "higher" if m in ("success", "accuracy", "score") else "lower"}
        for m, u in sorted(metrics.items())
    ]
    for b in behaviors:
        entities["method"].append(
            {
                "id": f"{ns}-{b['id']}",
                "name": f"Fictional {b['family']} method {b['id']}",
                "family": b["family"],
                "synthetic": True,
            }
        )
    for i, parameters in enumerate([3, 7, 14, 24, 32, 48, 70, 96]):
        entities["model"].append(
            {
                "id": f"{ns}-model-{i}",
                "name": f"Fictional LM {parameters}B",
                "parameters_b": parameters,
                "synthetic": True,
            }
        )
    benchmarks = sorted({r["benchmark_id"] for t in templates for r in t["claims"]})
    benchmark_map = {b: f"{ns}-benchmark-{i}" for i, b in enumerate(benchmarks)}
    entities["benchmark"] = [
        {"id": value, "name": f"Fictional task suite {i}", "shape_source_id": key, "synthetic": True}
        for i, (key, value) in enumerate(benchmark_map.items())
    ]
    pi = 0
    known_scopes = set()
    while len(rows) < n:
        template = rng.choice(templates)
        pid = f"{ns}-paper-{pi:05}"
        entities["paper"].append(
            {
                "id": pid,
                "title": f"Fictional browser study {pi}",
                "synthetic": True,
                "pdf_path": None,
                "shape_source_paper": template["paper_id"],
                "profile_sha256": profile["sha256"],
            }
        )
        claims = template["claims"]
        cfgs, scopes, reports, runs = {}, {}, {}, set()
        configurations = {}
        for claim in claims:
            if len(rows) >= n:
                break
            source_cfg = claim["configuration_id"]
            if source_cfg not in cfgs:
                b = rng.choice(behaviors)
                cfg = f"{pid}-cfg-{len(cfgs):03}"
                effect = rng.gauss(0, ASSUMPTIONS["configuration_effect_relative_sd"])
                cfgs[source_cfg] = (cfg, effect)
                modality = (
                    None if rng.random() < ASSUMPTIONS["missing_modality_probability"] else b["modality"]
                )
                entities["method_configuration"].append(
                    {
                        "id": cfg,
                        "paper_id": pid,
                        "name": f"Fictional configuration {pi}.{len(cfgs)}",
                        "method_id": f"{ns}-{b['id']}",
                        "model_id": f"{ns}-model-{rng.randrange(8)}",
                        "description": b["description"],
                        "behavior_id": b["id"],
                        "modality": modality,
                        "actual_modality": b["modality"],
                        "semantic_truth": {"hierarchical": b["hierarchical"]},
                        "settings": {
                            "memory": b["memory"],
                            "tools": b["tools"],
                            "max_steps": 30,
                            "temperature": rng.choice([0, 0.1, 0.2]),
                        },
                        "settings_status": "fictional_generator_truth",
                        "synthetic": True,
                    }
                )
                configurations[cfg] = entities["method_configuration"][-1]
            cfg, effect = cfgs[source_cfg]
            source_scope = claim["reporting_group"]
            if source_scope not in reports:
                group = f"{pid}-report-{len(reports):03}"
                benchmark = benchmark_map[claim["benchmark_id"]]
                cohort = rng.randrange(2)
                scope = f"{benchmark}-cohort-{cohort}"
                reports[source_scope] = group
                scopes[source_scope] = scope
                entities["reporting_group"].append(
                    {
                        "id": group,
                        "paper_id": pid,
                        "benchmark_id": benchmark,
                        "coverage": "stored_generated_claims_only",
                        "shape_source_group": source_scope,
                        "synthetic": True,
                    }
                )
                if scope not in known_scopes:
                    known_scopes.add(scope)
                    entities["comparison_scope"].append(
                        {
                            "id": scope,
                            "benchmark_id": benchmark,
                            "task_set_id": f"{scope}-tasks",
                            "evaluator_revision": "fictional-eval-v1",
                            "protocol_id": "fictional-30-step-budget-v1",
                            "verified": True,
                            "synthetic": True,
                        }
                    )
                entities["evaluation_context"].append(
                    {"id": group, "comparison_scope": scope, "benchmark_id": benchmark, "synthetic": True}
                )
            group, scope = reports[source_scope], scopes[source_scope]
            run_id = f"{cfg}-{group.rsplit('-', 1)[-1]}-run"
            if run_id not in runs:
                runs.add(run_id)
                entities["experiment_run"].append(
                    {
                        "id": run_id,
                        "configuration_id": cfg,
                        "comparison_scope": scope,
                        "seed": 0,
                        "aggregation": "fictional_reported_result",
                        "synthetic": True,
                    }
                )
            # Sampled values only establish a synthetic distribution. There is
            # no forced monotone relation between capabilities and score rank.
            scale = max(abs(float(claim["raw_value"])), 1)
            value = float(claim["raw_value"]) + scale * (
                effect + rng.gauss(0, ASSUMPTIONS["claim_noise_relative_sd"])
            )
            if claim["unit"] == "percent":
                value = max(0, min(100 if claim["raw_unit"] == "percent" else 1, value))
            elif claim["unit"] != "source_score":
                value = max(0, value)
            raw = f"{value:.{claim['printed_decimal_places']}f}"
            normalized = float(Decimal(raw) * Decimal(claim["normalization_factor"]))
            oid = f"{ns}-claim-{len(rows):06}"
            evidence = f"{oid}-table"
            configuration = configurations[cfg]
            entities["evidence"].append(
                {
                    "id": evidence,
                    "paper_id": pid,
                    "source_kind": "fictional_table_cell",
                    "page": 1 + len(reports) // 3,
                    "run_id": run_id,
                    "synthetic": True,
                    "profile_sha256": profile["sha256"],
                }
            )
            row = Observation(
                id=oid,
                paper_id=pid,
                configuration_id=cfg,
                reporting_group=group,
                comparison_scope=scope,
                benchmark_id=benchmark_map[claim["benchmark_id"]],
                metric_id=claim["metric_id"],
                value=normalized,
                raw_value=raw,
                raw_unit=claim["raw_unit"],
                unit=claim["unit"],
                normalization_factor=claim["normalization_factor"],
                printed_decimal_places=claim["printed_decimal_places"],
                evidence_id=evidence,
                agent_kind=claim["agent_kind"],
                modality=configuration["modality"],
                origin="generated_source_informed",
                synthetic=True,
                result_identity=oid,
                result_identity_status="generated_reported_result",
                annotation_status="fictional_generator_truth",
            )
            # Repeated/conflicting claims are atomic at all requested scale boundaries.
            coin = rng.random()
            repeat = (
                coin
                < ASSUMPTIONS["duplicate_report_probability"] + ASSUMPTIONS["conflicting_report_probability"]
            )
            repeat = repeat and len(rows) + 1 < n and len(rows) % 1000 != 999
            conflict = repeat and coin < ASSUMPTIONS["conflicting_report_probability"]
            if conflict:
                cid = f"{oid}-conflict"
                row = row.model_copy(
                    update={
                        "conflict": True,
                        "conflict_group": cid,
                        "result_identity_status": "generated_conflicting_source_reports",
                    }
                )
                entities["source_conflict"].append(
                    {"id": cid, "resolution_status": "unresolved", "synthetic": True}
                )
            rows.append(row)
            if repeat:
                second_id = f"{ns}-claim-{len(rows):06}"
                second_evidence = f"{second_id}-prose"
                entities["evidence"].append(
                    {
                        "id": second_evidence,
                        "paper_id": pid,
                        "source_kind": "fictional_repeated_prose",
                        "page": 1,
                        "run_id": run_id,
                        "synthetic": True,
                    }
                )
                updates = {"id": second_id, "evidence_id": second_evidence, "result_identity": oid}
                if conflict:
                    changed = Decimal(raw) + Decimal(1).scaleb(-claim["printed_decimal_places"]) * (
                        -1 if Decimal(raw) > 0 else 1
                    )
                    updates.update(
                        raw_value=str(changed), value=float(changed * Decimal(row.normalization_factor))
                    )
                    for identifier in (oid, second_id):
                        entities["conflict_member"].append({"conflict_id": cid, "observation_id": identifier})
                else:
                    updates["result_identity_status"] = "generated_repeated_source_claim"
                rows.append(Observation.model_validate(dict(row.model_dump(), **updates)))
        pi += 1
    related = prune_entities(rows, entities)
    audit(rows, related)
    return rows, related


def description_records(entities):
    papers = {p["id"] for p in entities["paper"]}
    result = []
    for c in entities["method_configuration"]:
        pid = c["paper_id"]
        if pid not in papers:
            raise ValueError("Configuration does not identify its fictional source paper")
        result.append(
            {
                "id": c["id"],
                "configuration_id": c["id"],
                "paper_id": pid,
                "content": c["description"],
                "label": "method_configuration",
                "representation": "fictional_generated_description",
                "synthetic": True,
                "behavior_id": c["behavior_id"],
            }
        )
    return result
