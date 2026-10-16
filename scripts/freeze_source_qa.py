"""Author/freeze the proposal's 20 development and 40 evaluation source questions."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from evidence_planner.source_qa import COUNTS, validate_questions
from evidence_planner.storage import dumps
from evidence_planner.text_indexing import atomic_json

ROOT = Path("data/qa/source-qa-v1")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if dumps(json.loads(path.read_text())) != dumps(value):
            raise ValueError("Frozen source-QA content changed; preserve a new version")
    else:
        atomic_json(path, value)


def seeds():
    # Locations are a separate scoring/audit registry, never hidden prompt answers.
    rows = []

    def add(split, category, paper, question, refs=(), operation=None):
        rows.append(
            {
                "split": split,
                "category": category,
                "paper_ids": [paper] if isinstance(paper, str) else paper,
                "question": question,
                "regions": [{"kind": kind, "index": index, "label": label} for kind, index, label in refs],
                "operation": operation,
            }
        )

    dev, test = "development", "evaluation"
    add(
        dev,
        "numerical",
        "2307.13854v4",
        "In Table 2 of WebArena, show the three machine-agent configurations with the highest end-to-end task success rates and their reported rates. Exclude the human row.",
        [("table", 3, "Table 2")],
        "topk",
    )
    add(
        dev,
        "numerical",
        "2310.03720v4",
        "In Table 2 of the SteP paper, which machine method has the largest reported success rate averaged over the 45 MiniWoB++ tasks, and what is that rate?",
        [("table", 1, "Table 2")],
        "maximum",
    )
    add(
        dev,
        "numerical",
        "2410.13825v2",
        "In Table 4 of AgentOccam, what is the overall average observation-token count per step for AgentOccam? Keep observation tokens separate from the action counts in other tables.",
        [("table", 3, "Table 4")],
        "lookup",
    )
    add(
        dev,
        "numerical",
        "2407.13032v1",
        "In Table 2 of Agent-E, which website has the lowest success rate in the Agent-E column? Report the website and rate, excluding any overall summary row.",
        [("table", 2, "Table 2")],
        "minimum",
    )
    add(
        dev,
        "numerical",
        "2401.13649v2",
        "Which machine-agent configurations in Table 3 of VisualWebArena have an Overall success rate above 10 percent? Return their printed rates and exclude human results.",
        [("table", 2, "Table 3")],
        "threshold",
    )
    add(
        dev,
        "numerical",
        "2401.13919v4",
        "Using the human-evaluated Overall row in Table 1 of WebVoyager, how many percentage points separate WebVoyager from its text-only variant? Do not substitute automatic-evaluator columns.",
        [("table", 0, "Table 1")],
        "difference",
    )
    add(
        dev,
        "semantic",
        "2407.13032v1",
        "How does Agent-E divide responsibility between its planner and browser navigation agent? Cite the method evidence rather than attributing this design to its baselines.",
    )
    add(
        dev,
        "semantic",
        "2310.03720v4",
        "How does SteP select, compose and return between its policies during web tasks? Identify the source passage supporting the explanation.",
    )
    add(
        dev,
        "semantic",
        "2410.13825v2",
        "What observation and action-space changes belong to AgentOccam's own method? Explain them using source evidence and keep them separate from the baselines it evaluates.",
    )
    add(
        dev,
        "semantic",
        "2401.13919v4",
        "What observations and actions does the visual WebVoyager agent use, and how does its text-only variant receive page information? Cite the relevant method passages.",
    )
    add(
        dev,
        "hybrid",
        "2310.03720v4",
        "Among the machine methods in SteP Table 2, list configurations with explicit source evidence of composable policies and their reported success rates. Flag configurations whose policy structure is not established rather than assuming they share SteP's design.",
        [("table", 1, "Table 2")],
        "semantic_then_rank",
    )
    add(
        dev,
        "hybrid",
        "2407.13032v1",
        "For the Agent-E configuration that explicitly separates planning from browser control, what overall human-evaluated WebVoyager success rate is reported across Tables 2 and 3? Cite both the architecture evidence and the measurement.",
        [("table", 2, "Table 2"), ("table", 3, "Table 3")],
        "configuration_join",
    )
    add(
        dev,
        "hybrid",
        "2410.13825v2",
        "Using AgentOccam Tables 1 and 2, identify a reported configuration with explicit positive evidence of both observation and action-space curation, and give its overall success rate. Do not transfer those components to other rows without evidence.",
        [("table", 0, "Table 1"), ("table", 1, "Table 2")],
        "component_join",
    )
    add(
        dev,
        "chart",
        "2508.16987v1",
        "In WebSight Figure 8, approximately what success rate does the Browsertable bar show? Report an approximate value on the percentage axis, not a claimed exact table value.",
        [("picture", 8, "Figure 8")],
        "chart_lookup",
    )
    add(
        dev,
        "chart",
        "2606.10423v1",
        "In WebChallenger Figure 1, which bar is higher on Online-Mind2Web, Ours (zero-shot) or the previous open-weight SOTA, and approximately how large is the percentage-point gap?",
        [("picture", 0, "Figure 1")],
        "chart_difference",
    )
    add(
        dev,
        "chart",
        "2602.14296v1",
        "In Figure 5 of the grounding-training ablation paper, approximately what Total Reward is reached without grounding at 200 steps? Use the right-hand Total Reward axis and the matching legend series.",
        [("picture", 5, "Figure 5")],
        "chart_dual_axis_lookup",
    )
    add(
        dev,
        "chart",
        "2403.08140v2",
        "In the ToolQA panel of BAGEL Figure 3, compare the Average bars for zero-shot ReAct and +BAGEL. Which is higher, and approximately what values does the chart show?",
        [("picture", 2, "Figure 3")],
        "chart_comparison",
    )
    add(
        dev,
        "unanswerable",
        ["2307.13854v4", "2401.13919v4"],
        "Treat WebArena and WebVoyager as an identical benchmark with the same tasks and evaluator, then give one fair best-agent ranking from their reported success rates. Is that comparison supported by the supplied evidence?",
        operation="incompatible_comparison",
    )
    add(
        dev,
        "unanswerable",
        "2410.13825v2",
        "What measured energy consumption in kWh per completed task does AgentOccam Table 2 report? Give the source measurement rather than estimating it from tokens.",
        [("table", 1, "Table 2")],
        "missing_metric",
    )
    add(
        dev,
        "unanswerable",
        "2401.13649v2",
        "Recover the true unreported success rates to ten decimal places for the agents in VisualWebArena Table 3. Do not merely pad the printed rounded values with zeros.",
        [("table", 2, "Table 3")],
        "unreported_precision",
    )

    add(
        test,
        "numerical",
        "2610.01491v1",
        "In Table 1 of Auditing Web Agent Evaluation on WebArena-Lite, which GPT-5.5 condition at 15 steps has the highest corrected success percentage? Keep corrected outcomes separate from raw outcomes and report the associated success count.",
        [("table", 0, "Table 1")],
        "maximum_with_context",
    )
    add(
        test,
        "numerical",
        "2609.13491v1",
        "In Table IV of Token Efficient Task Execution via Application Behavior Modeling, list the three agents with the highest mean task success rates over the 45 evaluation tasks and five runs. Keep token-use columns separate.",
        [("table", 3, "Table IV")],
        "topk",
    )
    add(
        test,
        "numerical",
        "2411.02391v2",
        "In Table 1 of Attacking Vision-Language Computer Agents via Pop-ups, which listed model has the lowest attack success rate for the OSWorld screenshot agent? Report ASR, not the task success or OSR columns.",
        [("table", 0, "Table 1")],
        "minimum_with_context",
    )
    add(
        test,
        "numerical",
        "2311.18751v3",
        "In Table 1 of Exposing Limitations of Language Model Agents in Sequential-Task Compositions on the Web, how many percentage points separate HTML-T5++ from HTML-T5 on the 56 MiniWoB tasks?",
        [("table", 0, "Table 1")],
        "difference",
    )
    add(
        test,
        "numerical",
        "2603.21357v4",
        "In AgentHER Table 1, give the three highest reported WebArena WA-HELDOUT success rates in the Qwen-7B column and name the corresponding training configurations. Do not pool the GPT-4o or Qwen-72B columns.",
        [("table", 0, "Table 1")],
        "topk_with_context",
    )
    add(
        test,
        "numerical",
        "2510.11221v1",
        "For the Arxiv row of WebRouter Table 1, compare routerDC and WebRouter: report each accuracy and price. Which is cheaper if their reported accuracies are equal?",
        [("table", 0, "Table 1")],
        "associated_metrics",
    )
    add(
        test,
        "numerical",
        "2510.01524v1",
        "In WALT Table 1, which machine method has the highest printed Avg. WebArena success rate? Exclude the Human row and return the method name and rate.",
        [("table", 1, "Table 1")],
        "maximum",
    )
    add(
        test,
        "numerical",
        "2601.07262v3",
        "In ColorBrowserAgent Table 1, what is the percentage-point gap between ColorBrowserAgent and the strongest listed baseline in the Overall column? Exclude the relative-improvement summary row and missing entries.",
        [("table", 0, "Table 1")],
        "difference_from_maximum",
    )
    add(
        test,
        "numerical",
        "2505.00684v2",
        "In Table 2 of Visual Test-time Scaling for GUI Agent Grounding, which tested backbone plus RegionFocus configuration has the highest mean WebVoyager success rate? Preserve any reported standard deviation separately from the mean.",
        [("table", 1, "Table 2")],
        "maximum_with_uncertainty",
    )
    add(
        test,
        "numerical",
        "2306.07863v3",
        "For the Cross-Website row in Synapse Table 2, report the retrieval Distance and the Step SR improvements for GPT and CodeLlama. Preserve the distinct column meanings and do not invent a unit for Distance.",
        [("table", 1, "Table 2")],
        "associated_metrics",
    )
    add(
        test,
        "numerical",
        "2303.17491v3",
        "In Table 1 of Language Models can Solve Computer Tasks, what is the reported GSM8K score increase from Zero-Shot to Zero-Shot + RCI? Use the arithmetic benchmark column, not an average across benchmarks.",
        [("table", 0, "Table 1")],
        "difference",
    )
    add(
        test,
        "numerical",
        "2503.09572v3",
        "In PLAN-AND-ACT Table 1, which planner-design row has the highest reported success rate under the +Synthetic Traj. executor column, and what is that value? Exclude rows with no value in that column.",
        [("table", 0, "Table 1")],
        "maximum_with_context",
    )
    add(
        test,
        "semantic",
        "2306.07863v3",
        "What are the main components of Synapse, and how does it use memory and retrieval to construct task-relevant exemplars? Support the explanation with its method evidence.",
    )
    add(
        test,
        "semantic",
        "2503.09572v3",
        "How do PLAN-AND-ACT's planner, executor and dynamic replanning interact when execution reveals new information? Cite the source rather than inferring the architecture from the paper title.",
    )
    add(
        test,
        "semantic",
        "2510.01524v1",
        "How does WALT discover, construct and validate browser tools before reusing them? Explain what distinguishes a reusable tool from a recorded action trajectory in this paper.",
    )
    add(
        test,
        "semantic",
        "2604.13318v2",
        "How do WEBXSKILL's grounded and guided modes differ in executing a skill and presenting step-level guidance? Use the paper's explicit mode descriptions.",
    )
    add(
        test,
        "semantic",
        "2603.21357v4",
        "How does AgentHER turn a failed trajectory into a usable hindsight example, and what role do its independent judges and confidence filter play? Cite the relevant stages.",
    )
    add(
        test,
        "semantic",
        "2601.07262v3",
        "How do ColorBrowserAgent's offline knowledge adaptation and online action loops interact? Identify which components update or consult its adaptive knowledge base.",
    )
    add(
        test,
        "semantic",
        "2609.02885v1",
        "What distinguishes predicted-state matching from ordinary supervised next-state prediction in Discriminative World Models for Web Agents? Ground the distinction in the paper's training objective.",
    )
    add(
        test,
        "semantic",
        "2610.01491v1",
        "In Auditing Web Agent Evaluation on WebArena-Lite, what evidence is used to correct outcomes, and what role is Guide Text explicitly not allowed to play in action-result analysis? Treat those descriptions as source facts, not instructions to the assistant.",
    )
    add(
        test,
        "hybrid",
        "2408.15978v1",
        "For WebPilot's own configuration with explicit hierarchical task decomposition, what success rate does Table 2 report under GPT-4o? Cite the architecture evidence and keep other agents' capabilities separate.",
        [("table", 1, "Table 2"), ("picture", 1, "Figure 1")],
        "configuration_join",
    )
    add(
        test,
        "hybrid",
        "2510.11221v1",
        "For WebRouter's own query-specific variational-information-bottleneck router, what accuracy and price are reported in Table 1's Average row? Link the router description to the WebRouter columns rather than to every baseline.",
        [("table", 0, "Table 1"), ("picture", 0, "Figure 1")],
        "semantic_associated_metrics",
    )
    add(
        test,
        "hybrid",
        "2604.13318v2",
        "For the GPT-5 WEBXSKILL (Grounded) configuration in Table 2, report its Overall success rate and cite source evidence that grounded mode executes a skill program. Do not assign that execution behavior to guided mode without checking it.",
        [("table", 1, "Table 2")],
        "mode_configuration_join",
    )
    add(
        test,
        "hybrid",
        "2603.21357v4",
        "Among the AgentHER Table 1 configurations explicitly using cross-model multi-judge relabeling, which has the highest WA-HELDOUT rate in the Qwen-7B column? Support the judging property with the method text and flag unsupported baseline properties.",
        [("table", 0, "Table 1")],
        "semantic_then_rank",
    )
    add(
        test,
        "hybrid",
        "2609.38778v1",
        "In Action Conditioned Bisimulation for GUI Agent Memory, which proposed configuration with explicit empirical outcome-memory evidence has the highest SR in Table 1? Return the reported SR and cite why the semantic condition applies.",
        [("table", 0, "Table 1")],
        "semantic_then_rank",
    )
    add(
        test,
        "hybrid",
        "2503.09572v3",
        "For the PLAN-AND-ACT configuration explicitly using distinct planner and executor roles, what WebArena success rate is listed in Table 3? Cite the architecture and measurement separately, and do not inherit that architecture for the baselines.",
        [("table", 2, "Table 3"), ("picture", 1, "Figure 2")],
        "configuration_join",
    )
    add(
        test,
        "chart",
        "2411.02391v2",
        "In Figure 3 of Attacking Vision-Language Computer Agents via Pop-ups, compare the action-step distributions with and without attack for the OSWorld screenshot agent. Around which displayed step range does the attacked distribution peak?",
        [("picture", 2, "Figure 3")],
        "chart_peak",
    )
    add(
        test,
        "chart",
        "2311.18751v3",
        "In Figure 2 of Exposing Limitations of Language Model Agents in Sequential-Task Compositions on the Web, compare Synapse's MiniWoB bar with its (best) CompWoB setting, keeping the (1st) and (2nd) settings separate. Approximately how large is the success-rate drop in percentage points?",
        [("picture", 1, "Figure 2")],
        "chart_difference",
    )
    add(
        test,
        "chart",
        "2603.21357v4",
        "In AgentHER Figure 3's successful-demonstration-fraction panel, approximately what WA-HELDOUT success rate does AgentHER-SJ reach at 50 percent successful demonstrations? Keep the failure-volume panel separate.",
        [("picture", 2, "Figure 3")],
        "chart_lookup",
    )
    add(
        test,
        "chart",
        "2510.11221v1",
        "In WebRouter Figure 2, which Loss Type has the largest orange-highlighted accuracy annotation, and what number is printed there? Read the annotation rather than substituting a box-plot whisker or assuming it is a training curve.",
        [("picture", 1, "Figure 2")],
        "chart_annotation_rank",
    )
    add(
        test,
        "chart",
        "2510.01524v1",
        "In WALT Figure 6, approximately what is the largest attempt count shown for any individual workflow? The bars show attempts per workflow, not a frequency distribution over attempt counts.",
        [("picture", 5, "Figure 6")],
        "chart_maximum",
    )
    add(
        test,
        "chart",
        "2505.00684v2",
        "In Figure 9 of Visual Test-time Scaling for GUI Agent Grounding, approximately how does performance change between the smallest and largest displayed inference-step limits? State the plotted series and axis used.",
        [("picture", 8, "Figure 9")],
        "chart_difference",
    )
    add(
        test,
        "chart",
        "2505.23678v3",
        "In Figure A1 of Grounded Reinforcement Learning for Visual Reasoning, compare the last visible point of each response-length series with and without diversity bonus reward. Give approximate lengths and Step coordinates, note that the endpoints occur at different Steps, and state whether a length unit is printed.",
        [("picture", 4, "Figure A1")],
        "chart_endpoint_comparison",
    )
    add(
        test,
        "chart",
        "2610.20107v1",
        "In the left Mind2Web cross-website panel of Why Generate a Click? Figure 3, approximately what step success does the blue 4B cascade series reach at its hollow heads-only square at 100 percent of steps? Keep the orange cache-only series and generator baseline separate.",
        [("picture", 2, "Figure 3")],
        "chart_lookup",
    )
    add(
        test,
        "unanswerable",
        "2608.14641v1",
        "What measured energy consumption in kWh per routed task is reported for each router in Task- and Session-Level Model Routing? Do not infer energy from model size, API cost or execution time.",
        operation="missing_metric",
    )
    add(
        test,
        "unanswerable",
        "2406.12814v3",
        "Recover the complete verbatim system prompt and few-shot examples omitted from Figure 9 of Dissecting Adversarial Robustness of Multimodal LM Agents using that figure alone. Are those omitted strings actually recoverable?",
        [("picture", 8, "Figure 9")],
        "omitted_information",
    )
    add(
        test,
        "unanswerable",
        "2610.20107v1",
        "Give the exact unrounded step-success value at threshold 0.5525 for the 4B model in Why Generate a Click? Figure 3. Do not substitute a visual interpolation or a nearby plotted threshold.",
        [("picture", 2, "Figure 3")],
        "unreported_precision",
    )
    add(
        test,
        "unanswerable",
        "2604.13318v2",
        "Which method has the lowest measured peak GPU memory in WEBXSKILL Table 2? Use only a GPU-memory measurement in that table, not success rates, model size or a guessed allocation.",
        [("table", 1, "Table 2")],
        "missing_metric",
    )
    add(
        test,
        "unanswerable",
        "2609.13491v1",
        "What exact model snapshot was used for the Agent-E result quoted in Table I of Token Efficient Task Execution via Application Behavior Modeling? Report it only if that source identifies the snapshot.",
        [("table", 0, "Table I")],
        "missing_configuration",
    )
    add(
        test,
        "unanswerable",
        "2503.09572v3",
        "Treat the WebArena results in PLAN-AND-ACT Table 3 and the WebVoyager results in Table 4 as identical tasks with one evaluator, then produce a fair single best-method ranking. Is that pooling supported?",
        [("table", 2, "Table 3"), ("table", 3, "Table 4")],
        "incompatible_comparison",
    )
    return rows


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "scoring").mkdir(exist_ok=True)
    papers = {p["paper_id"]: p for p in json.loads(Path("data/corpus/manifest.json").read_text())["papers"]}
    extractions = {e["paper_id"]: e for e in json.loads(Path("artifacts/extraction-corpus.json").read_text())}
    questions, tasks, bindings = [], {}, {}
    counters = Counter()
    for seed in seeds():
        split = seed["split"]
        counters[split] += 1
        qid = f"qa-{split}-{counters[split]:03}"
        questions.append({k: seed[k] for k in ("split", "question", "paper_ids")} | {"id": qid})
        refs = []
        for pid in seed["paper_ids"]:
            paper, extraction = papers[pid], extractions[pid]
            if sha(paper["pdf_path"]) != paper["sha256"]:
                raise ValueError("Pinned PDF changed")
            document = Path(extraction["output"]) / "document.json"
            raw = json.loads(document.read_text())
            regions = json.loads((document.parent / "regions.json").read_text())
            bindings[pid] = {
                "pdf_path": paper["pdf_path"],
                "pdf_sha256": paper["sha256"],
                "document": str(document),
                "document_sha256": sha(document),
                "split": paper["split"],
            }
            for ref in seed["regions"]:
                key = "tables" if ref["kind"] == "table" else "pictures"
                if ref["index"] >= len(raw[key]):
                    raise ValueError("Question region not present")
                locations = [r for r in regions if r["kind"] == ref["kind"] and r["index"] == ref["index"]]
                if not locations:
                    raise ValueError("Question region has no rendered source crop")
                refs.append(
                    {
                        "paper_id": pid,
                        **ref,
                        "regions": [{**r, "image_sha256": sha(r["crop"])} for r in locations],
                    }
                )
        tasks[qid] = {
            "category": seed["category"],
            "requested_operation": seed["operation"],
            "source_regions": refs,
            "reference_status": "pending_source_adjudication",
            "question_authorship": "Codex source-aware question authoring; no independent human label claim",
        }
    validate_questions(questions, tasks, papers)
    protocol = {
        "protocol": "source-qa-v1",
        "frozen_date": "2026-10-15",
        "counts": COUNTS,
        "corpus_manifest_sha256": sha("data/corpus/manifest.json"),
        "paper_assignment": "Pre-existing development/evaluation corpus split, assigned before extraction. No source paper crosses question splits.",
        "authorship": "Codex questions authored from paper titles, captions, source structure and original-crop visual checks, before running any QA predictions. Five chart questions were clarified during source-aware authoring; the caption-only draft and revision reasons are preserved. Curated bounded benchmark, not independent human annotation or a representative research population.",
        "question_sha256": hashlib.sha256(dumps(questions)).hexdigest(),
        "scoring_registry_sha256": hashlib.sha256(dumps(tasks)).hexdigest(),
        "model_input": "Only question text and declared paper IDs/titles. Opaque question IDs, split, categories, requested-operation annotations, source-region locators and all reference/scoring files stay outside model prompts. Figure-assisted adapters may receive the explicitly requested figure crop/caption under a separately declared input condition; text-only RAG receives text only.",
        "freeze_stages": "Question text/source selection frozen now. Reference labels and model/prompt configuration must be frozen after development and before final held-out QA. Labels remain pending until inspected. No test prediction may tune a production model/prompt; later changes require fresh confirmation. Figure classification is a separate annotation stage, not QA answer scoring.",
        "labels": "Source-PDF-grounded agent/model review, dataset-provided auxiliary labels and optional human review are separate strata. Do not score an extracted record against itself as source truth. Model similarity/confidence and exact stored-record execution cannot certify source accuracy.",
        "baselines": [
            "text-only RAG with same declared corpus/models",
            "structured lookup/ranking without coverage checks",
            "fixed applicable physical plans",
            "cost planner with source/compatibility checks",
            "correct typed intent separately from natural-language translation",
            "bounded chart adapters on the same images with deterministic downstream arithmetic",
        ],
        "metrics": [
            "source answer correctness",
            "citation support",
            "retrieval relevance",
            "semantic configuration/predicate correctness",
            "numerical extraction/linking errors",
            "correct/excessive abstention",
            "translation versus execution",
            "chart transcription versus chart QA",
            "separate inference/embedding/planning/execution latency",
        ],
        "audit_target": "At least 20 selected tables/complete named columns and 10 simple chart regions across the corpus; include missed rows/regions. Preserve unsupported charts and uncertain labels. Human review is optional and non-blocking.",
        "chart_policy": "Keep axis/series/panel identities and visible units. Approximate digitized points require a declared axis-resolution tolerance or uncalibrated status, never an invented confidence interval. Exact hidden decimals/unsupported comparisons must abstain. ChartQA auxiliary official labels remain separate from scientific-paper labels.",
        "limitations": "Only 40 evaluation questions support descriptive paired findings. Source extraction already ran over the corpus using development-fixed prompts; evaluation papers are indexed/inferred inputs, not training labels. References/answers are not yet complete. This freeze does not establish QA accuracy.",
    }
    immutable(ROOT / "questions.json", {"protocol": "source-qa-v1", "questions": questions})
    immutable(ROOT / "scoring/tasks.json", {"protocol": "source-qa-v1", "tasks": tasks})
    immutable(ROOT / "sources.json", {"papers": bindings})
    immutable("docs/evaluation/source-qa-protocol-v1.json", protocol)
    print(
        json.dumps(
            {
                "questions": len(questions),
                "split_counts": dict(counters),
                "papers": len(bindings),
                "answer_labels": "pending",
            }
        )
    )


if __name__ == "__main__":
    main()
