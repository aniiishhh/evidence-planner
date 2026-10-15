"""Rebuild the small, source-audited planning fixture; no model/API calls.

The labels below were transcribed after inspecting rendered source PDF pages.
They are a bounded Codex visual audit, not independent human gold labels and not
an automated extractor. No claims about unselected evidence are made.
"""
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/pilot"
manifest = json.loads((DEST / "paper-manifest.json").read_text())
papers = {p["slug"]: p for p in manifest["papers"]}
tables = {}


def add(table, **row):
    tables.setdefault(table, []).append(row)
    return row["id"] if "id" in row else None


add("corpus_generation", id="pilot-v0", created_date="2026-10-14",
    status="planning_fixture", description="Selected cells and paraphrased method evidence from five pinned papers.")
for slug, p in papers.items():
    add("paper", id=p["paper_id"], generation_id="pilot-v0", title=p["title"],
        year=int("20" + p["paper_id"][:2]), pdf_path=p["pdf_path"],
        pdf_sha256=p["sha256"], pdf_pages=p["pages"], source_url=p["pdf_url"])
for key, name in [("wa", "WebArena"), ("wv", "WebVoyager"), ("vwa", "VisualWebArena")]:
    add("benchmark", id=key, name=name, version=None, version_status="unknown")


def ev(key, slug, page, label, kind="table", **locator):
    return add("evidence", id=key, paper_id=papers[slug]["paper_id"], page=page,
               label=label, evidence_type=kind, locator_json=json.dumps(locator),
               bbox_json=None, review_status="codex_source_audited",
               review_method="Rendered page plus full-page text; independent human review pending")


def config(key, method, base, settings=None, human=False):
    if not any(x["id"] == method for x in tables.get("method", [])):
        add("method", id=method, name=method)
    return add("method_configuration", id=key, method_id=method, base_model=base,
               agent_kind="human" if human else "machine", settings_json=json.dumps(settings or {}))


def ctx(key, slug, bench, count, subset="all", **protocol):
    return add("evaluation_context", id=key, paper_id=papers[slug]["paper_id"],
               benchmark_id=bench, task_count=count, task_set_id=None,
               task_set_status="size_reported_identity_not_verified", subset=subset,
               evaluator_revision=None, protocol_json=json.dumps(protocol),
               compatibility_status="source_local_only")


ctx("wa-main", "webarena", "wa", 812, aggregation="reported overall SR")
ctx("wa-human", "webarena", "wa", 170, aggregation="one task per template")
ctx("step-main", "step", "wa", 804, aggregation="printed mean over WebArena intents", policy_prompt_cap=4000)
ctx("occ-main", "agentoccam", "wa", 812, evaluator="paper discusses corrected evaluators; code revision not yet verified")
ctx("occ-shopping", "agentoccam", "wa", 187, subset="Shopping", aggregation="within-site SR")
ctx("e-main", "agent-e", "wv", 643, environment="live websites", task_edits="paper page 7 reports shifting fixed dates by eight months")
ctx("vwa-main", "visualwebarena", "vwa", 910, aggregation="overall SR")
ctx("vwa-human", "visualwebarena", "vwa", 230, aggregation="sampled human task set")
for key, name, unit, direction, definition in [
    ("success", "Task success rate", "percent", "higher", {"population": "evaluation context", "weighting": "preserve source aggregation"}),
    ("actions", "Mean number of actions", "actions_per_task", None, {"conditioning": "source mean", "not_quality_order": True}),
    ("tct-success", "Mean duration of successful tasks", "seconds", "lower", {"conditioning": "successful tasks only"}),
    ("tct-failed", "Mean duration of failed tasks", "seconds", None, {"conditioning": "failed tasks only"}),
    ("llm-calls", "Mean number of LLM calls", "calls_per_task", None, {"conditioning": "successes and failures"}),
]:
    add("metric", id=key, name=name, normalized_unit=unit, direction=direction, definition_json=json.dumps(definition))


def obs(key, conf, context, raw, slug, page, table, row, column, metric="success",
        ratio=False, origin="measured_in_paper", conflict=None):
    eid = ev("ev-" + key, slug, page, table, row=row, column=column)
    add("configuration_evidence", configuration_id=conf, evidence_id=eid, relation="reports_measurement")
    factor = Decimal(100) if ratio else Decimal(1)
    unit = "ratio" if ratio else next(m["normalized_unit"] for m in tables["metric"] if m["id"] == metric)
    add("observation", id=key, configuration_id=conf, context_id=context, metric_id=metric,
        evidence_id=eid, raw_value=raw, raw_unit=unit,
        normalized_value=str(Decimal(raw) * factor), normalization_factor=str(factor),
        printed_decimal_places=len(raw.partition(".")[2]), source_origin=origin,
        validation_status="source_conflict" if conflict else "source_audited",
        conflict_group=conflict, result_identity_status="source_claim_not_cross_paper_deduplicated", is_synthetic=0)


wa = [
    ("wa-bison", "TEXT-BISON-001", True, True, "5.05"),
    ("wa-g35-direct-hint", "GPT-3.5", False, True, "6.41"),
    ("wa-g35-cot-hint", "GPT-3.5", True, True, "8.75"),
    ("wa-g4-cot-hint", "GPT-4", True, True, "11.70"),
    ("wa-g35-direct", "GPT-3.5", False, False, "5.10"),
    ("wa-g35-cot", "GPT-3.5", True, False, "6.16"),
    ("wa-g4-cot", "GPT-4", True, False, "14.41"),
]
for key, base, cot, hint, value in wa:
    config(key, "WebArena-baseline", base, {"cot": cot, "unachievable_hint": hint})
    obs(key + "-sr", key, "wa-main", value, "webarena", 8, "Table 2", f"{base}; CoT={cot}; UA hint={hint}", "SR")
config("wa-human", "Human-reference", None, human=True)
obs("wa-human-sr", "wa-human", "wa-human", "78.24", "webarena", 8, "Table 2", "Human", "SR", origin="human_reference")

for key, name, sr, act in [("step-flat4", "Flat-4k", "0.20", "6.44"),
                           ("step-flat8", "Flat-8k", "0.23", "7.25"),
                           ("step", "SteP", "0.33", "10.0")]:
    config(key, name, "gpt-4-turbo", {"prompt_cap": 8000 if key == "step-flat8" else 4000})
    obs(key + "-sr", key, "step-main", sr, "step", 7, "Table 1", "Mean all WebArena intents", name + " suc", ratio=True)
    obs(key + "-actions", key, "step-main", act, "step", 7, "Table 1", "Mean all WebArena intents", name + " #act", metric="actions")

occ = [("occ-webrep", "WebArena-replication", "GPT-4-Turbo", "16.5", "16.6"),
       ("occ-steprep", "SteP-replication", "GPT-4-Turbo", "33.3", "33.2"),
       ("occ-awm", "AWM", "GPT-4", "35.5", None),
       ("occ-webpilot", "WebPilot", "GPT-4o", "37.2", None),
       ("occ", "AgentOccam", "GPT-4-Turbo", "43.1", "40.6")]
for key, name, base, value, shopping in occ:
    config(key, name, base, {"model_snapshot": "gpt-4-turbo-2024-04-09" if base == "GPT-4-Turbo" else None})
    origin = "reported_baseline" if key in ("occ-awm", "occ-webpilot") else "measured_in_paper"
    obs(key + "-sr", key, "occ-main", value, "agentoccam", 8, "Table 2", name, "SR (%)", origin=origin)
    if shopping:
        obs(key + "-shopping-sr", key, "occ-shopping", shopping, "agentoccam", 8, "Table 2", name, "Shopping", origin=origin)

for key, name, value in [("e-he-text", "He-et-al-text", "44.3"),
                          ("e-he-multi", "He-et-al-multimodal", "57.1"),
                          ("e-wilbur", "Wilbur", "52.6"), ("e", "Agent-E", "73.1")]:
    config(key, name, None, {"base_model_status": "not_yet_audited"})
    obs(key + "-sr", key, "e-main", value, "agent-e", 10, "Table 3", name, "Overall",
        origin="measured_in_paper" if key == "e" else "reported_baseline",
        conflict="e-overall-conflict" if key == "e" else None)
for key, raw, metric, row in [("e-tct-success", "150", "tct-success", "TCT (Success)"),
                              ("e-tct-failed", "220", "tct-failed", "TCT (Failed)"),
                              ("e-calls", "25.0", "llm-calls", "LLM Calls Total")]:
    obs(key, "e", "e-main", raw, "agent-e", 10, "Table 3", row, "Overall", metric=metric)
obs("e-prose-sr", "e", "e-main", "73.2", "agent-e", 3, "Introduction prose", "Overall result claim", "success rate",
    origin="prose_claim", conflict="e-overall-conflict")
# Correct the evidence kind for the prose claim.
next(e for e in tables["evidence"] if e["id"] == "ev-e-prose-sr")["evidence_type"] = "text"
add("source_conflict", id="e-overall-conflict", description="Table 3 prints 73.1%; introduction/conclusion print 73.2%. Preserve both, do not choose a canonical value.", resolution_status="unresolved")
for oid in ("e-sr", "e-prose-sr"):
    add("conflict_member", conflict_id="e-overall-conflict", observation_id=oid)

vwa = [("vwa-gpt4-text", "GPT-4", "text_only", "7.25"),
       ("vwa-gpt4-caption", "GPT-4", "caption_augmented", "12.75"),
       ("vwa-gpt4v", "GPT-4V", "multimodal", "15.05"),
       ("vwa-gpt4v-som", "GPT-4V", "multimodal_som", "16.37"),
       ("vwa-gemini", "Gemini-Pro", "multimodal", "6.04"),
       ("vwa-gemini-som", "Gemini-Pro", "multimodal_som", "5.71"),
       ("vwa-cogvlm", "CogVLM", "multimodal", "0.33"),
       ("vwa-cogvlm-som", "CogVLM", "multimodal_som", "0.33")]
for key, base, mode, value in vwa:
    config(key, "VWA-baseline-" + base, base, {"input_mode": mode, "examples": 3})
    obs(key + "-sr", key, "vwa-main", value, "visualwebarena", 8, "Table 3", f"{mode}: {base}", "Overall")
config("vwa-human", "Human-reference", None, human=True)
obs("vwa-human-sr", "vwa-human", "vwa-human", "88.70", "visualwebarena", 8, "Table 3", "Human Performance", "Overall", origin="human_reference")

# Paraphrases, not verbatim extractions or model-generated embeddings.
chunks = [
    ("wa-method", "webarena", 7, "Section 4", "The baseline compares direct action prediction with reasoning before an action; configurations also vary an unachievable-task hint.", [x[0] for x in wa]),
    ("step-method", "step", 6, "Section 5.1", "SteP combines a library of task policies dynamically. Flat baselines combine policy instructions into one prompt; the paper evaluates 804 WebArena tasks.", ["step", "step-flat4", "step-flat8"]),
    ("occ-method", "agentoccam", 7, "Section 4", "AgentOccam filters previous observations using pivotal elements and a planning tree; its method aligns actions and observations with the language model.", ["occ"]),
    ("e-method", "agent-e", 1, "Abstract", "Agent-E separates planning and browser execution in a hierarchical design and distills noisy page observations.", ["e"]),
    ("vwa-method", "visualwebarena", 7, "Sections 5.1-5.3", "The benchmark compares text, caption-augmented, and multimodal inputs, including screenshots annotated with set-of-marks identifiers.", [x[0] for x in vwa]),
]
for key, slug, page, label, content, configs in chunks:
    eid = ev("ev-" + key, slug, page, label, "text", scope="selected method description")
    add("text_chunk", id=key, evidence_id=eid, content=content, representation="codex_paraphrase_for_planning_fixture")
    for conf in configs:
        add("configuration_text", configuration_id=conf, chunk_id=key, relation="describes_configuration_or_its_ablation")

for conf, value in [("step", "true"), ("step-flat4", "false"), ("step-flat8", "false"), ("e", "true")]:
    add("capability_annotation", configuration_id=conf, predicate_id="uses_decomposed_policy_control", value=value,
        evidence_id="ev-e-method" if conf == "e" else "ev-step-method",
        annotation_policy="pilot-decomposed-control-v1", review_status="codex_audited_human_review_pending")

for slug, p in papers.items():
    regions = sorted({(e["page"], e["label"]) for e in tables["evidence"] if e["paper_id"] == p["paper_id"]})
    add("extraction_manifest", paper_id=p["paper_id"], selected_regions_json=json.dumps(regions),
        extraction_method="Selected-cell transcription checked against rendered pages and extracted text",
        coverage_scope="only selected cells/claims; not complete tables or PDFs", original_pdf_recall=None,
        review_note="No automated extraction accuracy or corpus-level coverage measured. Missing fields remain null.")

for item in tables["evidence"]:
    if item["evidence_type"] == "text":
        item["review_method"] = "Full-page source text; independent human review pending"

out = {"fixture_version": "pilot-v0", "annotation_status": "Codex visual audit; independent human review pending",
       "tables": tables, "empty_contract_tables": ["embedding_reference", "chart_series", "chart_point"]}
(DEST / "fixture.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({"counts": {k: len(v) for k, v in tables.items()}, "no_inference_or_planner_benchmark": True}, indent=2))
