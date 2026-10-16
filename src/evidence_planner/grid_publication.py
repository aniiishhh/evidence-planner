"""Compile source-only geometric grids into scoped engine observations."""

import hashlib
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from .corpus_linking import benchmark_for, unit_for
from .grid_roles import source_consistent_roles, validate_roles
from .grounded_tables import METRIC_ANCHORS
from .models import Observation
from .pdf_tokens import digest, validate_pack

PUBLICATION_PROTOCOL = "pdf-grid-publication-v1"
METRIC_NAMES = {
    "success": ("Success rate", "higher", "percent"),
    "failure_rate": ("Failure rate", "lower", "percent"),
    "accuracy": ("Accuracy", "higher", "percent"),
    "latency": ("Completion time", "lower", "seconds"),
    "tokens": ("Token usage", "lower", "tokens"),
    "calls": ("LLM calls", "lower", "calls"),
    "actions": ("Actions", "lower", "count"),
}


def source_unit(metric, parsed, header, title, conditions, captions):
    context = " ".join([header, title, conditions])
    if metric in ("success", "accuracy"):
        known = unit_for(metric, " ".join([header, title]), " ".join(captions), parsed)
        return known or ("source_scale_unresolved", "source_scale_unresolved", "1")
    if metric == "failure_rate":
        if (
            parsed["explicit_percent"]
            or "%" in conditions
            or re.search(r"failures?[^.;]{0,60}(?:\(%\)|percent)", context, re.I)
        ):
            return "percent", "percent", "1"
    elif metric == "latency":
        known = unit_for(metric, context, "", parsed)
        if known:
            return known
    elif metric == "tokens":
        complete = context + " " + " ".join(captions)
        denominators = set(re.findall(r"\btokens?\s*(?:per|/)\s*(step|action)s?\b", complete, re.I))
        if len(denominators) == 1:
            unit = "tokens_per_" + denominators.pop().lower()
            return unit, unit, "1"
        if (
            not denominators
            and re.search(r"\btokens?\b", complete, re.I)
            and not re.search(r"\bper\b|/", complete)
        ):
            return "tokens", "tokens", "1"
    elif metric == "calls" and re.search(r"\b(?:llm\s+)?calls?\b", context, re.I):
        return "calls", "calls", "1"
    elif (
        metric == "actions"
        and re.search(r"\bactions?\b|\bsteps?\b", context, re.I)
        and not re.search(r"\bper\b|/", context)
    ):
        return "count", "count", "1"
    return "source_scale_unresolved", "source_scale_unresolved", "1"


def row_axes(row, field_roles):
    axes, issues = [], []
    covered = {i for span in row["spanning_fields"] for i in span["fields"]}
    for field in row["fields"]:
        fi, role = field["field"], field_roles[field["field"]]
        if role == "unknown":
            issues.append("unknown_metadata_role")
        if role == "ignored" or fi in covered:
            continue
        if not field["value"]["token_ids"]:
            issues.append("unresolved_required_metadata")
            continue
        axes.append(
            {
                "fields": [fi],
                "role": role,
                "header": field["header"]["text"] or "unlabeled_source_axis",
                "text": field["value"]["text"],
                "token_ids": field["value"]["token_ids"],
                "basis": field["basis"],
            }
        )
    for span in row["spanning_fields"]:
        roles = {field_roles[i] for i in span["fields"]} - {"ignored"}
        if not roles:
            continue
        if "unknown" in roles or "condition" in roles and len(roles) > 1:
            issues.append("ambiguous_joint_metadata_role")
            continue
        role = "method" if "method" in roles else next(iter(roles))
        axes.append(
            {
                "fields": span["fields"],
                "role": role,
                "header": " / ".join(h["text"] for h in span["headers"]),
                "text": span["value"]["text"],
                "token_ids": span["value"]["token_ids"],
                "basis": span["basis"],
            }
        )
    return sorted(axes, key=lambda a: a["fields"]), issues


def compile_grid(pack, grid, role_report, source, paper):
    validate_pack(pack)
    if grid["sha256"] != digest({k: v for k, v in grid.items() if k != "sha256"}):
        raise ValueError("Geometric grid integrity mismatch")
    if role_report["grid_sha256"] != grid["sha256"] or role_report["token_pack_sha256"] != pack["sha256"]:
        raise ValueError("Role report is bound to another grid or token pack")
    normalized, repairs = source_consistent_roles(grid, role_report["raw_roles"])
    if normalized != role_report["roles"] or repairs != role_report["source_consistency_repairs"]:
        raise ValueError("Source-consistent role interpretation changed")
    roles = validate_roles(pack, grid, normalized)
    by_band = {b.band: b for b in roles.bands}
    entities = defaultdict(dict)
    observations, refused = [], []
    paper_id, ti = paper["paper_id"], grid["region_identity"]["index"]

    def put(kind, record):
        old = entities[kind].get(record["id"])
        if old is not None and old != record:
            raise ValueError(f"Inconsistent {kind} source identity")
        entities[kind][record["id"]] = record

    put("paper", dict(paper, id=paper_id))
    configs, row_configs = {}, {}
    for band in grid["bands"]:
        role = by_band[band["id"]]
        if role.row_axis != "configuration" or role.issues:
            continue
        field_roles = {f.field: f.role for f in role.field_roles}
        for ri, row in enumerate(band["rows"]):
            axes, issues = row_axes(row, field_roles)
            identity_axes = [a for a in axes if a["role"] in ("method", "configuration")]
            methods = [a["text"] for a in axes if a["role"] == "method"]
            if issues or not methods:
                refused.append({"band": band["id"], "row": ri, "reason": issues or ["no_source_method_axis"]})
                continue
            semantic_axes = [{k: a[k] for k in ("fields", "role", "header", "text")} for a in identity_axes]
            config = f"pdf-{paper_id}-t{ti}-cfg{digest(semantic_axes)[:16]}"
            method_name = "; ".join(methods)
            method = f"pdf-{paper_id}-t{ti}-method{digest(method_name)[:16]}"
            record = {
                "id": config,
                "method_id": method,
                "name": "; ".join(f"{a['header']}={a['text']}" for a in identity_axes),
                "source_axes": semantic_axes,
                "settings_status": "source_printed_fields_only",
                "semantic_status": "not_inherited_from_reporting_paper",
                "modality": None,
            }
            put("method", {"id": method, "name": method_name, "identity_status": "source_table_only"})
            put("method_configuration", record)
            configs[config] = {
                "config": config,
                "method_name": method_name,
                "axes": axes,
                "agent": "human"
                if re.fullmatch(
                    r"humans?(?:\s+(?:performance|baseline|expert|evaluation))?", method_name, re.I
                )
                else "machine",
            }
            row_configs[band["id"], ri] = configs[config]
    effective_title = ""
    for band in grid["bands"]:
        role = by_band[band["id"]]
        effective_title = band["title"]["text"] or effective_title
        if role.issues or role.row_axis == "unknown" or role.metric not in METRIC_NAMES:
            refused.append({"band": band["id"], "reason": "unsupported_or_ambiguous_source_roles"})
            continue
        owner = None
        if role.row_axis == "condition":
            matches = []
            for config in configs.values():
                name = re.sub(r"\s*\([^()]*\)\s*$", "", config["method_name"]).strip()
                if len(name) >= 3 and re.search(
                    r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", band["title"]["text"], re.I
                ):
                    matches.append(config)
            if len(matches) != 1:
                refused.append(
                    {
                        "band": band["id"],
                        "reason": "section_owner_not_a_unique_literal_configuration",
                        "matches": len(matches),
                    }
                )
                continue
            owner = matches[0]
        for ri, row in enumerate(band["rows"]):
            config = owner or row_configs.get((band["id"], ri))
            if config is None:
                continue
            axes, issues = row_axes(row, {f.field: f.role for f in role.field_roles})
            if issues:
                refused.append({"band": band["id"], "row": ri, "reason": issues})
                continue
            conditions = [a for a in axes if a["role"] == "condition"]
            if role.row_axis == "condition" and not conditions:
                refused.append({"band": band["id"], "row": ri, "reason": "condition_axis_missing"})
                continue
            for cell in row["cells"]:
                parsed = cell["measurement"]
                if parsed is None:
                    continue
                header = cell["header"]["text"]
                metric_context = " ".join(
                    [header, effective_title, *source["captions"], *(a["text"] for a in conditions)]
                )
                metric_context = re.sub(
                    r"\btokens?\s*(?:per|/)\s*(?:step|action)s?\b", "tokens", metric_context, flags=re.I
                )
                if not re.search(METRIC_ANCHORS[role.metric], metric_context, re.I):
                    refused.append(
                        {
                            "band": band["id"],
                            "row": ri,
                            "column": cell["column"],
                            "reason": "metric_lacks_literal_source_anchor",
                        }
                    )
                    continue
                raw_unit, unit, factor = source_unit(
                    role.metric,
                    parsed,
                    header,
                    effective_title,
                    " ".join(a["text"] for a in conditions),
                    source["captions"],
                )
                value = Decimal(parsed["raw_value"]) * Decimal(factor)
                if value < 0 or unit == "percent" and value > 100:
                    refused.append(
                        {
                            "band": band["id"],
                            "row": ri,
                            "column": cell["column"],
                            "reason": "out_of_metric_domain",
                        }
                    )
                    continue
                name, direction, conventional = METRIC_NAMES[role.metric]
                metric = role.metric if unit == conventional else role.metric + "__" + unit
                put(
                    "metric",
                    {
                        "id": metric,
                        "name": name
                        + (" (printed scale; unit unresolved)" if unit == "source_scale_unresolved" else ""),
                        "normalized_unit": unit,
                        "direction": direction,
                        "base_metric": role.metric,
                        "unit_status": "unresolved_preserved"
                        if unit == "source_scale_unresolved"
                        else "source_anchored",
                    },
                )
                context = {
                    "header": header,
                    "section": effective_title,
                    "conditions": [{"header": a["header"], "text": a["text"]} for a in conditions],
                    "metric": metric,
                }
                group = f"pdf-{paper_id}-t{ti}-group{digest(context)[:16]}"
                benchmark, status = benchmark_for(
                    header, " ".join(source["captions"]), f"source-{paper_id}-t{ti}"
                )
                put("benchmark", {"id": benchmark, "name": benchmark, "identity_status": status})
                put(
                    "reporting_group",
                    {
                        "id": group,
                        "paper_id": paper_id,
                        "table_index": ti,
                        "header": header,
                        "context_axes": (
                            [{"header": "Source section", "text": effective_title}] if effective_title else []
                        )
                        + [
                            {"header": "Condition", "source_header": c["header"], "text": c["text"]}
                            for c in context["conditions"]
                        ],
                        "coverage": "pdf_word_grid_accepted_subset_only",
                        "compatibility": "source_local_reporting_not_experimental_equivalence",
                        "controls_status": "task_set_evaluator_protocol_unresolved",
                    },
                )
                put(
                    "evaluation_context",
                    {"id": group, "benchmark_id": benchmark, "verified": False, "source_context": context},
                )
                evidence = "pdf-word-" + digest(cell["value"]["token_ids"])[:24]
                region = next((r for r in source.get("regions", []) if r["page"] == pack["page"]), None)
                put(
                    "evidence",
                    {
                        "id": evidence,
                        "paper_id": paper_id,
                        "source_kind": "pdf_word_grid",
                        "page": pack["page"],
                        "source_sha256": pack["pdf_sha256"],
                        "source_document": source.get("source_document"),
                        "source_document_sha256": source.get("source_document_sha256"),
                        "table_index": ti,
                        "raw_text": cell["value"]["text"],
                        "raw_row_label": entities["method_configuration"][config["config"]]["name"],
                        "column_label": header,
                        "value_token_ids": cell["value"]["token_ids"],
                        "header_token_ids": cell["header"]["token_ids"],
                        "source_fields": row["fields"],
                        "source_spanning_fields": row["spanning_fields"],
                        "section_title": band["title"],
                        "condition_axes": conditions,
                        "owner_resolution": "unique_literal_method_in_section_title"
                        if owner
                        else "explicit_source_row",
                        "model_owner_tokens": role.owner_tokens,
                        "uncertainty_raw": parsed["uncertainty_raw"],
                        "uncertainty_kind": parsed["uncertainty_kind"],
                        "source_marks": parsed["source_marks"],
                        "grid_sha256": grid["sha256"],
                        "token_pack_sha256": pack["sha256"],
                        "model": role_report["inference"]["model"],
                        "review_status": "automatic_source_interpretation_not_human_reviewed",
                        **(
                            {
                                "crop": region["crop"],
                                "crop_sha256": hashlib.sha256(Path(region["crop"]).read_bytes()).hexdigest(),
                            }
                            if region
                            else {}
                        ),
                    },
                )
                observations.append(
                    Observation(
                        id=evidence + "-" + metric,
                        paper_id=paper_id,
                        configuration_id=config["config"],
                        reporting_group=group,
                        benchmark_id=benchmark,
                        metric_id=metric,
                        value=float(value),
                        raw_value=parsed["raw_value"],
                        raw_unit=raw_unit,
                        unit=unit,
                        normalization_factor=factor,
                        printed_decimal_places=parsed["printed_decimal_places"],
                        evidence_id=evidence,
                        agent_kind=config["agent"],
                        origin="source_origin_unresolved",
                        result_identity=evidence,
                        result_identity_status="pdf_word_only_cross_source_identity_unresolved",
                        annotation_status="automatic_pdf_words_geometry_and_roles_checked",
                    )
                )
    return observations, {k: list(v.values()) for k, v in entities.items()}, refused
