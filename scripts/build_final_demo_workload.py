#!/usr/bin/env python3
"""Build the source-grounded, curated 80-question final demo candidate."""

from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = Path("artifacts/revamp/accuracy-routing-v2/workload.json")
ACCURACY_RESULT = Path("docs/results/accuracy-routing-v2.json")
REFERENCES = Path("data/revamp/corpus-v1/qa/references-final.json")
CHARTS = Path("data/revamp/corpus-v1/qa/chart-demo-v1.json")
SEARCHABLE = Path("data/revamp/corpus-v1/searchable.json")
OUT = Path("data/revamp/corpus-v1/qa/final-demo-v1.json")


NUMERIC_IDS = [
    "2305.16653v1:numeric", "2406.12814v3:numeric", "2506.03533v2:numeric",
    "2608.00335v1:numeric", "2202.08137v2:numeric", "2606.17645v1:numeric",
    "2601.07262v3:numeric", "2609.13491v1:numeric", "2408.15978v1:numeric",
    "2603.20366v2:numeric", "2609.34321v1:numeric", "2210.03945v2:numeric",
    "2406.14596v6:numeric", "2410.00689v2:numeric",
]
PILOT_IDS = [f"RDEV-{n:03d}" for n in (4, 5, 7, 8, 9, 10, 11, 12)]
NARROW_TEXT_IDS = [
    "1902.07257v1:text:1", "2202.08137v2:text:1", "2303.17491v3:text:1",
    "2307.12856v4:text:1", "2406.14596v6:text:1", "2409.07429v1:text:1",
    "2410.00689v2:text:1", "2603.20340v3:text:1", "2606.17645v1:text:1",
    "1902.07257v1:text:0", "2305.16653v1:text:0", "2601.07262v3:text:0",
]

BROAD_SPECS = [
    ("memory", "Across the papers in this collection, what are some ways browser agents store or reuse information from earlier tasks? Give at least two cited examples.", ["2409.07429v1:text:1", "2603.00503v1:text:0", "2606.10423v1:text:0"]),
    ("reusable_tools", "Which papers describe reusable tools, skills, or APIs for web agents, and how are those artifacts obtained? Give at least two cited examples.", ["2504.07079v1:text:0", "2605.24785v2:text:1", "2606.17645v1:text:1"]),
    ("planning_search", "How do web-agent papers use planning or tree search to choose actions? Describe at least two source-backed approaches.", ["2512.12692v1:text:0", "2604.17821v2:text:0", "2305.16653v1:text:0"]),
    ("input_reduction", "How do studies reduce or summarize irrelevant visual and page content before an agent acts? Give source-backed examples.", ["2603.00503v1:text:0", "2606.10423v1:text:0", "2609.27770v1:text:0"]),
    ("feedback_refinement", "How do papers use feedback to revise web-agent plans, actions, or outcomes? Give at least two cited examples.", ["2305.16653v1:text:0", "2410.00689v2:text:0", "2602.15384v1:text:0"]),
    ("demonstrations_workflows", "Which studies build demonstrations or reusable workflows from agent interactions, and how do they use them? Cite examples.", ["2404.05902v1:text:0", "2409.07429v1:text:0", "2410.02907v2:text:1"]),
    ("world_models", "Which papers predict or simulate the consequences of candidate web actions before execution? Describe the approaches with citations.", ["2602.15384v1:text:0", "2609.02885v1:text:1"]),
    ("planner_executor", "How do papers divide high-level planning from low-level grounding or program execution? Give cited examples.", ["2307.12856v4:text:0", "2504.10127v2:text:1", "2604.17821v2:text:0"]),
    ("multimodal_inputs", "What input representations do these papers use for web or GUI agents, and how do they combine visual and structured content? Cite examples.", ["2306.00245v2:text:1", "2410.00689v2:text:1", "2506.02865v2:text:0"]),
    ("action_grounding", "How do papers connect a natural-language task to concrete interface actions? Give at least two source-backed examples.", ["2303.17491v3:text:1", "2504.10127v2:text:1", "2505.00684v2:text:1"]),
    ("verification", "What mechanisms do papers use to check an agent's progress or task completion? Describe source-backed examples.", ["2507.11662v3:text:1", "2410.00689v2:text:0", "2603.20340v3:text:1"]),
    ("page_filtering", "How do studies filter pages, DOM trees, or interaction histories before an agent acts, and what purpose does that serve? Cite examples.", ["2609.27770v1:text:0", "2606.10423v1:text:0", "2605.20291v2:text:1"]),
    ("transferable_procedures", "What reusable knowledge forms do papers propose for carrying browser-agent procedures across tasks or websites? Give cited examples.", ["2409.07429v1:text:1", "2606.17645v1:text:1", "2609.05511v1:text:0"]),
]

IMAGE_CHART_IDS = [
    "VIS-004", "VIS-012", "VIS-017", "VIS-020", "VIS-021", "VIS-022",
    "VIS-025", "VIS-028", "VIS-032", "CUR-001", "CUR-002", "CUR-003",
    "CUR-004", "CUR-007", "CUR-008", "CUR-009", "CUR-011",
]
METADATA_SPECS = [
    ("VIS-002", "FD-C-META-01", "axes", "What are the horizontal and vertical axis labels in the spontaneous self-evolution chart?"),
    ("VIS-003", "FD-C-META-02", "axes", "Which difficulty dimensions appear on the VisualWebArena task-proportion chart's axes?"),
    ("VIS-006", "FD-C-META-03", "series", "Which series are shown in the WebCoT generated-token distribution chart?"),
    ("VIS-011", "FD-C-META-04", "categories", "Which benchmark categories are labeled in WebChallenger's benchmark-results figure?"),
    ("VIS-023", "FD-C-META-05", "series", "Which model families appear in the legend of the Holo1 localization-performance chart?"),
    ("VIS-027", "FD-C-META-06", "axes", "What labels are used for the horizontal and vertical axes in the teacher-query chart?"),
    ("CUR-005", "FD-C-META-07", "series", "Which legend labels identify the groups in the human-versus-agent success-rate figure?"),
    ("CUR-006", "FD-C-META-08", "series", "Which series are shown in SkillWeaver's success-rate figure?"),
]

IMMUTABLE_TOP_LEVEL = ("protocol", "policy", "counts", "source_manifest", "runtime_catalog", "questions")
IMMUTABLE_QUESTION_FIELDS = ("id", "category", "question", "subcategory", "evidence_mode", "source_id", "reference", "source", "provenance")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def candidate_digest(document: dict) -> str:
    """Hash the frozen contract while ignoring status and appended outcomes."""
    material = {key: document[key] for key in IMMUTABLE_TOP_LEVEL if key in document}
    material["questions"] = [
        {key: question[key] for key in IMMUTABLE_QUESTION_FIELDS if key in question}
        for question in document["questions"]
    ]
    payload = json.dumps(material, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_output(target: Path, candidate: dict, *, freeze: bool = False) -> str:
    """Write a draft or explicitly freeze it; never rewrite an existing freeze."""
    candidate_hash = candidate_digest(candidate)
    if not target.exists():
        if freeze:
            raise ValueError("--freeze requires an existing candidate artifact")
        target.write_text(json.dumps(candidate, ensure_ascii=False, indent=2) + "\n")
        return "created_candidate"

    current = read(target)
    status = current.get("status")
    if status == "frozen":
        recorded_hash = current.get("frozen_candidate_sha256")
        actual_hash = candidate_digest(current)
        if not recorded_hash or recorded_hash != actual_hash:
            raise ValueError("Frozen artifact was modified; preserving the existing file")
        if candidate_hash != recorded_hash:
            raise ValueError("Current candidate differs from the frozen artifact; preserving the existing file")
        return "preserved_frozen"

    if status != "candidate":
        raise ValueError(f"Refusing to rewrite artifact with status {status!r}")
    if candidate_digest(current) != candidate_hash:
        if freeze:
            raise ValueError("Candidate changed since it was saved; refusing to freeze a different workload")
        target.write_text(json.dumps(candidate, ensure_ascii=False, indent=2) + "\n")
        return "updated_candidate"
    if not freeze:
        return "candidate_unchanged"

    frozen = current
    frozen["status"] = "frozen"
    frozen["frozen_candidate_sha256"] = candidate_hash
    target.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n")
    return "froze_candidate"


def evidence_from_qa(q: dict) -> dict:
    task = q.get("task", {})
    return {
        "paper_id": (q.get("paper_ids") or [None])[0],
        "title": task.get("title"),
        "short_name": task.get("short_name"),
        "section": task.get("section"),
        "caption": task.get("caption"),
        "header": task.get("header"),
        "source_ids": task.get("source_ids", []),
        "region_ids": task.get("region_ids", []),
        "source_text": task.get("source_text"),
        "source_quote": q.get("quote") or q.get("reference", {}).get("source_quote"),
    }


def original_record(q: dict, *, qid: str, category: str, subcategory: str, question: str | None = None) -> dict:
    kind = q.get("kind")
    if category == "numerical":
        ref = {"answer": q.get("answer"), "numeric": q.get("reference"), "task_reference": q.get("task", {}).get("reference")}
        ev = evidence_from_qa(q)
        mode = "none"
    else:
        ref = q.get("reference")
        ev = evidence_from_qa(q)
        mode = "none"
    return {
        "id": qid,
        "category": category,
        "question": question or q["question"],
        "subcategory": subcategory,
        "evidence_mode": mode,
        "source_id": q["id"],
        "reference": ref,
        "source": ev,
        "provenance": {"kind": "existing_reference_valid_qa", "workload_id": q["id"], "source_qa_path": str(REFERENCES)},
    }


def broad_semantic(spec, qa_index):
    name, question, source_ids = spec
    refs = [qa_index[sid] for sid in source_ids]
    examples = []
    for q in refs:
        r = q.get("reference", {})
        examples.append({
            "task_id": q["id"],
            "paper_id": (q.get("paper_ids") or [None])[0],
            "title": q.get("task", {}).get("title"),
            "source_ids": q.get("task", {}).get("source_ids", []),
            "source_quote": r.get("source_quote") or q.get("quote"),
            "source_text": q.get("task", {}).get("source_text"),
            "supported_answer_example": q.get("answer"),
        })
    return {
        "id": f"FD-S-BROAD-{name}",
        "category": "semantic",
        "question": question,
        "subcategory": "corpus_discovery",
        "evidence_mode": "none",
        "source_id": source_ids[0],
        "reference": {
            "answer": "Open-set source-backed discovery. The listed examples are illustrative, not exhaustive.",
            "required_facts": ["Give at least two distinct, relevant source-backed examples when the question asks for multiple examples.", "Describe each cited mechanism accurately; accept other relevant, correctly cited papers."],
            "accept_alternative_cited_sources": True,
            "examples": examples,
        },
        "source": {"supporting_source_ids": source_ids, "examples": examples},
        "provenance": {"kind": "curated_open_reference_from_reference_valid_qas", "source_qa_path": str(REFERENCES), "source_scope": "corpus"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="freeze the already-saved candidate after review")
    args = parser.parse_args()
    workload = read(ROOT / WORKLOAD)
    references = read(ROOT / REFERENCES)
    charts = read(ROOT / CHARTS)
    searchable = read(ROOT / SEARCHABLE)
    reference_rows = {q["id"]: q for q in references["questions"] if q.get("reference_valid") is True}
    workload_rows = {q["id"]: q for q in workload["questions"]}
    chart_rows = {q["id"]: q for q in charts["questions"]}
    extension_rows = {q["id"]: q for q in workload["questions"] if q.get("kind") == "planner_extension"}
    active_records_path = ROOT / searchable["path"] / "search-records.json"
    active_records = read(active_records_path)
    records_by_region = {}
    for row in active_records:
        for record_ref in row.get("record_refs", []):
            if record_ref.startswith("region:"):
                records_by_region.setdefault(record_ref, []).append(row)

    questions = []
    for i, source_id in enumerate(NUMERIC_IDS, 1):
        q = workload_rows[source_id]
        assert q.get("reference_valid") is True and source_id in reference_rows
        questions.append(original_record(q, qid=f"FD-N-DIR-{i:02d}", category="numerical", subcategory=q["task"]["operation"]))

    def pilot_record(source_id: str, qid: str):
        q = workload_rows[source_id]
        assert q.get("reference_valid") is True
        pattern = {
            "RDEV-004": "top_k", "RDEV-005": "max", "RDEV-007": "sum",
            "RDEV-008": "grouped_mean_count", "RDEV-009": "missing_count",
            "RDEV-010": "difference", "RDEV-011": "difference", "RDEV-012": "difference",
        }[source_id]
        return {
            "id": qid, "category": "numerical", "question": q["question"],
            "subcategory": pattern,
            "evidence_mode": "none", "source_id": source_id,
            "reference": q["reference"],
            "source": {"source_region_ids": q.get("reference", {}).get("source_region_ids", [])},
            "provenance": {"kind": "saved_source_supported_pilot_control", "workload_id": source_id, "source_qa_path": str(WORKLOAD)},
        }

    questions.extend(pilot_record(source_id, f"FD-N-CTRL-{i:02d}") for i, source_id in enumerate(PILOT_IDS, 1))

    # Eight linked-measurement requests include four paper-scoped and four corpus-wide requests.
    qa_hybrid_ids = ["2504.07079v1:text:1:rephrased", "2506.06698v1:text:1"]
    for i, source_id in enumerate(qa_hybrid_ids, 1):
        q = workload_rows[source_id]
        assert q.get("reference_valid") is True and source_id in reference_rows
        rec = original_record(q, qid=f"FD-N-HY-{i:02d}", category="numerical", subcategory="semantic_linked_measurement")
        rec["provenance"]["kind"] = "existing_reference_valid_linked_measurement_qa"
        rec["provenance"]["source_scope"] = "paper"
        questions.append(rec)

    walt = extension_rows["ROUTE-NL-08"]
    relevant_walt_excerpts = [x for x in walt["reference"]["source_excerpts"] if x.get("source", {}).get("paper_id") == "2510.01524v1" and x.get("source_span", {}).get("quote")]
    questions.append({
        "id": "FD-N-HY-03", "category": "numerical", "question": walt["question"],
        "subcategory": "semantic_linked_measurement", "evidence_mode": "none", "source_id": "ROUTE-NL-08",
        "reference": {"answer": "Return source-linked WALT measures with their names, units, and citations; report each result separately and do not invent arithmetic.", "accept_alternative_cited_measurements": True, "source_excerpts": relevant_walt_excerpts},
        "source": {"paper_id": "2510.01524v1", "source_excerpts": relevant_walt_excerpts},
        "provenance": {"kind": "curated_extension_reference", "workload_id": "ROUTE-NL-08", "source_path": str(WORKLOAD), "source_scope": "paper"},
    })

    autoweb = extension_rows["ROUTE-NL-09"]
    autoweb_excerpt_id = "source_text:2602.14296v1:paragraph:#/texts/174@0:712"
    autoweb_source_excerpts = [
        x for x in autoweb["reference"]["source_excerpts"]
        if x.get("source_span", {}).get("id") == autoweb_excerpt_id
    ]
    if len(autoweb_source_excerpts) != 1:
        raise ValueError(f"Expected one saved AutoWebWorld cost excerpt, found {len(autoweb_source_excerpts)}")
    construction_total = workload_rows["RDEV-007"]
    construction_reference = construction_total["reference"]
    questions.append({
        "id": "FD-N-HY-04", "category": "numerical", "question": autoweb["question"],
        "subcategory": "semantic_linked_measurement", "evidence_mode": "none", "source_id": "ROUTE-NL-09",
        "reference": {
            "answer": "Report separately: AutoWebWorld's average dataset cost is $0.04 USD per trajectory; its step-level thinking generation cost is $272.17 USD; the four-stage construction-cost total is $447.37 USD. Cite the AutoWebWorld cost passage for the first two measures and the RDEV-007 source table for the four-stage total. Do not merge these into one metric or compare them as equivalent quantities.",
            "required_facts": [
                "0.04 USD per trajectory, identified as AutoWebWorld's average dataset cost",
                "272.17 USD, identified as the step-level thinking generation cost",
                "447.37 USD, identified as the total across four construction stages",
                "Separate the measures and include source citations",
            ],
            "accept_alternative_cited_measurements": True,
            "source_excerpts": autoweb_source_excerpts,
            "linked_numeric_reference": construction_reference,
        },
        "source": {
            "paper_id": "2602.14296v1", "source_excerpts": autoweb_source_excerpts,
            "linked_numeric_reference": construction_reference,
            "linked_control_id": "RDEV-007",
            "source_region_ids": construction_reference.get("source_region_ids", []),
        },
        "provenance": {"kind": "curated_extension_reference", "workload_id": "ROUTE-NL-09", "source_path": str(WORKLOAD), "linked_numeric_workload_id": "RDEV-007", "source_scope": "paper"},
    })

    global_hybrid_specs = [
        ("ROUTE-NL-10", "Find passages across the research collection about memory in web agents and show their linked measured results, with metric names and source citations.", ["2606.10423v1:text:0", "2609.12404v1:numeric"]),
        ("ROUTE-NL-11", "Find passages across the research collection about agent planning and show linked measured results with metric names and citations. Keep each paper's result separate.", ["2604.17821v2:text:0", "2410.02052v5:numeric"]),
        ("ROUTE-NL-12", "Find passages across the research collection about reusable tools and show linked measured results with metric names and citations. Keep each paper's result separate.", ["2606.17645v1:text:1", "2604.13318v2:numeric"]),
        ("CORPUS-LINKED-BENCHMARK-OUTCOMES", "Across papers in this collection, find browser-agent benchmark outcomes and report each linked measure with its metric name, unit, and source citation. Keep each paper's result separate.", ["2506.02865v2:numeric", "2604.13318v2:numeric", "2610.06829v1:numeric"]),
    ]
    for i, (source_id, question, support_ids) in enumerate(global_hybrid_specs, 5):
        support = [reference_rows[sid] for sid in support_ids]
        examples = [{"task_id": q["id"], "paper_id": (q.get("paper_ids") or [None])[0], "answer": q.get("answer"), "reference": q.get("reference"), "source_quote": q.get("reference", {}).get("source_quote") or q.get("quote"), "source_text": q.get("task", {}).get("source_text"), "source_ids": q.get("task", {}).get("source_ids", [])} for q in support]
        questions.append({
            "id": f"FD-N-HY-{i:02d}", "category": "numerical", "question": question,
            "subcategory": "semantic_linked_measurement", "evidence_mode": "none", "source_id": source_id,
            "reference": {"answer": "Open-set linked evidence: give a relevant source-backed passage and at least one linked measurement with its metric, unit, and paper citation; do not compare or pool papers.", "accept_alternative_cited_measurements": True, "examples": examples},
            "source": {"supporting_source_ids": support_ids, "examples": examples},
            "provenance": {"kind": "curated_global_linked_reference", "derived_from_reference_valid_qa_ids": support_ids, "source_scope": "corpus"},
        })

    for source_id in IMAGE_CHART_IDS:
        q = chart_rows[source_id]
        assert q.get("reference", {}).get("answer") and q.get("source", {}).get("crop_sha256")
        questions.append({
            "id": f"FD-C-IMG-{source_id}", "category": "chart", "question": q["question"],
            "subcategory": q["subcategory"], "evidence_mode": "image", "source_id": source_id,
            "reference": q["reference"], "source": q["source"],
            "provenance": {"kind": "existing_curated_chart_reference", "chart_demo_path": str(CHARTS), "image_required": True},
        })

    for chart_id, qid, mode, question in METADATA_SPECS:
        chart = chart_rows[chart_id]
        region_id = chart["source"]["region_id"]
        supported = [r for r in records_by_region.get(region_id, []) if r.get("label") == "figure"]
        if not supported:
            raise ValueError(f"No active stored figure metadata for {chart_id} ({region_id})")
        record = next((r for r in supported if r.get("id", "").startswith("search:figure:")), supported[0])
        content = record["content"]
        if mode == "axes":
            labels = [line.split(": ", 1)[1] for line in content.splitlines() if line.startswith("axe label:")]
            answer = " and ".join(labels[:2])
            required = labels[:2]
        elif mode == "series":
            labels = [line.split(": ", 1)[1] for line in content.splitlines() if line.startswith("serie label:")]
            answer = ", ".join(labels)
            required = labels
        else:
            labels = [line.split(": ", 1)[1] for line in content.splitlines() if line.startswith("axe label:")]
            answer = ", ".join(labels[-1].split())
            required = labels[-1].split()
        if not required:
            raise ValueError(f"Metadata request {qid} has no supported labels")
        questions.append({
            "id": qid, "category": "chart", "question": question,
            "subcategory": f"stored_{mode}_labels", "evidence_mode": "metadata", "source_id": chart_id,
            "reference": {"answer": answer, "required_facts": required, "source_record_id": record["id"], "source_record_content": content, "source_record_sha256": record["content_sha256"]},
            "source": {**chart["source"], "metadata_record": {"id": record["id"], "label": record["label"], "representation": record.get("representation"), "content": content, "content_sha256": record["content_sha256"], "record_refs": record.get("record_refs", [])}},
            "provenance": {"kind": "active_stored_figure_metadata", "searchable_pointer": str(SEARCHABLE), "generation_id": searchable["generation_id"], "search_records_path": str(active_records_path)},
        })

    for i, source_id in enumerate(NARROW_TEXT_IDS, 1):
        q = reference_rows[source_id]
        assert q.get("kind") in ("method", "figure_context")
        questions.append(original_record(q, qid=f"FD-S-NARROW-{i:02d}", category="semantic", subcategory=q["kind"]))

    for spec in BROAD_SPECS:
        questions.append(broad_semantic(spec, reference_rows))

    questions.sort(key=lambda q: q["id"])
    counts = {category: sum(q["category"] == category for q in questions) for category in ("numerical", "chart", "semantic")}
    expected = {"numerical": 30, "chart": 25, "semantic": 25}
    if counts != expected:
        raise ValueError(f"Expected counts {expected}; got {counts}")
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate question IDs")
    if any(not q.get("reference") or not q.get("source_id") for q in questions):
        raise ValueError("Every candidate needs a scoring reference and source ID")
    if any(q["category"] == "chart" and q["evidence_mode"] not in ("metadata", "image") for q in questions):
        raise ValueError("Every chart question must declare metadata or image evidence mode")

    source_manifest = {
        str(path): {"sha256": sha(ROOT / path)}
        for path in (ACCURACY_RESULT, WORKLOAD, REFERENCES, CHARTS, SEARCHABLE)
    }
    source_manifest[str(active_records_path.relative_to(ROOT))] = {"sha256": sha(active_records_path), "generation_id": searchable["generation_id"]}
    runtime_catalog = [{k: q[k] for k in ("id", "category", "question", "subcategory", "evidence_mode")} for q in questions]
    output = {
        "protocol": "final-demo-v1",
        "status": "candidate",
        "policy": {
            "qualification": "Curated development demonstration; not a blind corpus-wide accuracy claim.",
            "selection": "Source selection may use historical reference validity and quality. Freeze questions and references before final evaluation; final scores must never drive replacement or selective retry.",
            "outcomes": "After freeze, retain every outcome, including unanswered, partial, and wrong results.",
            "scope": "Numerical questions are single-paper or single-source measurements. Corpus-wide linked requests return separate cited measures; no cross-paper numerical comparisons or pooling.",
            "runtime_boundary": "Only runtime_catalog is eligible for query-time use. References, answers, source quotes, source IDs, annotations, and route information stay evaluation-only.",
            "chart_modes": "Chart questions explicitly use stored supported metadata or the original source image. Metadata questions ask only about labels present in the active searchable generation.",
        },
        "counts": counts,
        "source_manifest": source_manifest,
        "runtime_catalog": runtime_catalog,
        "questions": questions,
    }
    target = ROOT / OUT
    target.parent.mkdir(parents=True, exist_ok=True)
    action = write_output(target, output, freeze=args.freeze)
    print(json.dumps({"path": str(OUT), "action": action, "status": "frozen" if action == "froze_candidate" or action == "preserved_frozen" else "candidate", "counts": counts, "chart_modes": {m: sum(q["evidence_mode"] == m for q in questions if q["category"] == "chart") for m in ("metadata", "image")}, "questions": len(questions)}))


if __name__ == "__main__":
    main()
