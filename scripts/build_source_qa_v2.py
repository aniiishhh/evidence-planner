"""Construct and freeze fresh source-QA v2 validation benchmark.

Constructs 20 fresh questions across held-out papers in the 100-paper corpus
covering numerical tables, semantic method specifications, hybrid condition
lookups, visual figure reading, and safe refusals.
"""

import json
from pathlib import Path

from evidence_planner.source_references import file_sha


def main():
    root = Path.cwd()
    v2_dir = root / "data/qa/source-qa-v2"
    if v2_dir.exists():
        raise FileExistsError("The v2 benchmark is immutable; create a new version")
    v2_dir.mkdir(parents=True)
    scoring_dir = v2_dir / "scoring"
    scoring_dir.mkdir(parents=True, exist_ok=True)

    manifest = {p["paper_id"]: p for p in json.loads((root / "data/corpus/manifest.json").read_text())["papers"]}

    papers = {
        "2409.07429v1": manifest["2409.07429v1"],
        "2604.08516v1": manifest["2604.08516v1"],
        "2609.12404v1": manifest["2609.12404v1"],
        "2609.05513v1": manifest["2609.05513v1"],
        "2507.11662v3": manifest["2507.11662v3"],
        "2506.06698v1": manifest["2506.06698v1"],
        "1902.07257v1": manifest["1902.07257v1"],
        "2603.20340v3": manifest["2603.20340v3"],
    }

    sources = {
        "protocol": "source-qa-sources-v2",
        "papers": {
            pid: {
                "paper_id": pid,
                "title": p["title"],
                "pdf_path": p["pdf_path"],
                "pdf_sha256": file_sha(root / p["pdf_path"]),
            }
            for pid, p in papers.items()
        },
    }
    (v2_dir / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")

    questions = [
        {
            "id": "qa-v2-001",
            "split": "validation",
            "paper_ids": ["2409.07429v1"],
            "question": "In Table 1 of Agent Workflow Memory (2409.07429v1), what is the Total SR and average step count (# Steps) reported for AWM (OURS), and how does its Total SR compare to SteP with human engineered workflows?",
        },
        {
            "id": "qa-v2-002",
            "split": "validation",
            "paper_ids": ["2409.07429v1"],
            "question": "In Table 2 of Agent Workflow Memory (2409.07429v1) on the cross-template subset of WebArena, what is the Total SR for AWM (OURS) compared to AutoEval and BrowserGymax-tree?",
        },
        {
            "id": "qa-v2-003",
            "split": "validation",
            "paper_ids": ["2604.08516v1"],
            "question": "In Table 2 of MolmoWeb (2604.08516v1), report the number of trajectories, total steps, and mixture ratio for the MolmoWebMix-Traj dataset.",
        },
        {
            "id": "qa-v2-004",
            "split": "validation",
            "paper_ids": ["2609.12404v1"],
            "question": "In Table 1 of VRL-Bench (2609.12404v1), for the DeepSeek-V4 Flash model on WebShop, which method achieves the highest SR@6, and what is its censored AvgT@6?",
        },
        {
            "id": "qa-v2-005",
            "split": "validation",
            "paper_ids": ["2609.05513v1"],
            "question": "In Table 1 of When and What to Teach (2609.05513v1) on MiniWoB, compare Trajectory SimPO and Trajectory SimPO + Query Gate in terms of success percentage of teacher (%T) and teacher calls (T. Calls).",
        },
        {
            "id": "qa-v2-006",
            "split": "validation",
            "paper_ids": ["2507.11662v3"],
            "question": "In Table 1 of Let's Think in Two Steps (2507.11662v3), what is the accuracy (Acc) and agreement bias (Bias) of Gemini 2.5 Flash with and without Self-Grounded Verification (SGV)?",
        },
        {
            "id": "qa-v2-007",
            "split": "validation",
            "paper_ids": ["2604.08516v1"],
            "question": "In Table 1 of MolmoWeb (2604.08516v1), what descriptions are defined for the atomic web skills 'find_and_open' and 'find_and_click'?",
        },
        {
            "id": "qa-v2-008",
            "split": "validation",
            "paper_ids": ["2604.08516v1"],
            "question": "According to Table 3 of MolmoWeb (2604.08516v1), list five actions available in MolmoWeb's action space and state how spatial coordinates are normalized during training.",
        },
        {
            "id": "qa-v2-009",
            "split": "validation",
            "paper_ids": ["2506.06698v1"],
            "question": "In Table 1 of Contextual Experience Replay (2506.06698v1), why is SteP (Sodhi et al., 2024) marked with an asterisk and set apart from the other methods?",
        },
        {
            "id": "qa-v2-010",
            "split": "validation",
            "paper_ids": ["2603.20340v3"],
            "question": "In ContractSkill (2603.20340v3) Table 1, what structured error codes are used by the deterministic verifier for element selector failure versus element state failure?",
        },
        {
            "id": "qa-v2-011",
            "split": "validation",
            "paper_ids": ["2609.05513v1"],
            "question": "In When and What to Teach (2609.05513v1), what are the distinct roles of the Query Gate and Turn Selection mechanisms in online student adaptation?",
        },
        {
            "id": "qa-v2-012",
            "split": "validation",
            "paper_ids": ["2506.06698v1"],
            "question": "In Table 1 of Contextual Experience Replay (2506.06698v1), compare CERhybrid with CERoffline: report their Average success rates and explain the methodological difference between offline and hybrid replay.",
        },
        {
            "id": "qa-v2-013",
            "split": "validation",
            "paper_ids": ["2507.11662v3"],
            "question": "In Table 1 of Let's Think in Two Steps (2507.11662v3), which model has the highest accuracy with SGV, and how does SGV's two-step verification mechanism mitigate agreement bias?",
        },
        {
            "id": "qa-v2-014",
            "split": "validation",
            "paper_ids": ["2409.07429v1"],
            "question": "In Table 1 of Agent Workflow Memory (2409.07429v1), what is the difference in average number of steps (# Steps) between AutoEval and AWM (OURS), and how does AWM reuse offline workflows to reduce execution steps?",
        },
        {
            "id": "qa-v2-015",
            "split": "validation",
            "paper_ids": ["2609.12404v1"],
            "question": "In Table 1 of VRL-Bench (2609.12404v1), how does ACE compare to Retry (no memory) across MiniWoB and WebShop for DeepSeek-V4 Flash in SR@6, and why are certain methods marked with an asterisk?",
        },
        {
            "id": "qa-v2-016",
            "split": "validation",
            "paper_ids": ["1902.07257v1"],
            "question": "In Figure 3 of DOM-Q-NET (1902.07257v1), which method corresponds to the red plotted bars, and what general trend does it exhibit relative to the blue and green baselines across the web tasks?",
        },
        {
            "id": "qa-v2-017",
            "split": "validation",
            "paper_ids": ["1902.07257v1"],
            "question": "In Figure 3 of DOM-Q-NET (1902.07257v1), what unit is printed on the vertical axis, and are exact success rate values labeled directly on the individual task bars?",
        },
        {
            "id": "qa-v2-018",
            "split": "validation",
            "paper_ids": ["2409.07429v1"],
            "question": "What is the measured kilowatt-hour (kWh) electrical power consumption per episode for AWM in Table 1 of Agent Workflow Memory (2409.07429v1)?",
        },
        {
            "id": "qa-v2-019",
            "split": "validation",
            "paper_ids": ["2604.08516v1"],
            "question": "In Table 2 of MolmoWeb (2604.08516v1), what is the reported monetary API dollar cost for collecting the Fara dataset?",
        },
        {
            "id": "qa-v2-020",
            "split": "validation",
            "paper_ids": ["2506.06698v1", "2609.12404v1"],
            "question": "Pool the success rates from Table 1 of Contextual Experience Replay (2506.06698v1) and Table 1 of VRL-Bench (2609.12404v1) into a single unified benchmark ranking. Is such pooling valid?",
        },
    ]

    tasks = {
        q["id"]: {
            "id": q["id"],
            "category": "numerical"
            if i < 6
            else "semantic"
            if i < 11
            else "hybrid"
            if i < 15
            else "chart"
            if i < 17
            else "unanswerable",
            "paper_ids": q["paper_ids"],
        }
        for i, q in enumerate(questions)
    }

    answers = {
        "qa-v2-001": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "AWM (OURS) Total SR is 35.5% with 5.9 average steps. SteP Total SR is 33.0%. AWM is 2.5 percentage points higher.",
            "required_facts": ["AWM Total SR: 35.5%", "AWM # Steps: 5.9", "SteP Total SR: 33.0%"],
            "numerical_targets": [
                {"value": "35.5", "unit": "percent", "condition": "AWM Total SR", "absolute_tolerance": "0"},
                {"value": "5.9", "unit": "count", "condition": "AWM # Steps", "absolute_tolerance": "0"},
                {"value": "33.0", "unit": "percent", "condition": "SteP Total SR", "absolute_tolerance": "0"},
            ],
            "source_regions": [{"paper_id": "2409.07429v1", "label": "Table 1"}],
        },
        "qa-v2-002": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "On the cross-template subset, AWM Total SR is 33.2%, compared to AutoEval (23.2%) and BrowserGymax-tree (20.5%).",
            "required_facts": ["AWM 33.2%", "AutoEval 23.2%", "BrowserGymax-tree 20.5%"],
            "numerical_targets": [
                {"value": "33.2", "unit": "percent", "condition": "AWM Total SR cross-template", "absolute_tolerance": "0"},
                {"value": "23.2", "unit": "percent", "condition": "AutoEval Total SR cross-template", "absolute_tolerance": "0"},
                {"value": "20.5", "unit": "percent", "condition": "BrowserGym Total SR cross-template", "absolute_tolerance": "0"},
            ],
            "source_regions": [{"paper_id": "2409.07429v1", "label": "Table 2"}],
        },
        "qa-v2-003": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "MolmoWebMix-Traj has 278.5K trajectories, 2.2M steps, and a mixture ratio of 0.80.",
            "required_facts": ["278.5K trajectories", "2.2M steps", "0.80 mixture ratio"],
            "numerical_targets": [
                {"value": "278.5", "unit": "thousands", "condition": "MolmoWebMix-Traj trajectories", "absolute_tolerance": "0"},
                {"value": "2.2", "unit": "millions", "condition": "MolmoWebMix-Traj steps", "absolute_tolerance": "0"},
                {"value": "0.80", "unit": "ratio", "condition": "MolmoWebMix-Traj mixture ratio", "absolute_tolerance": "0"},
            ],
            "source_regions": [{"paper_id": "2604.08516v1", "label": "Table 2"}],
        },
        "qa-v2-004": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "For DeepSeek-V4 Flash on WebShop, ACE achieves the highest SR@6 of 59.0%, with a censored AvgT@6 of 3.91.",
            "required_facts": ["ACE is highest", "59.0% SR@6", "3.91 AvgT@6"],
            "numerical_targets": [
                {"value": "59.0", "unit": "percent", "condition": "ACE WebShop SR@6", "absolute_tolerance": "0"},
                {"value": "3.91", "unit": "trials", "condition": "ACE WebShop censored AvgT@6", "absolute_tolerance": "0"},
            ],
            "source_regions": [{"paper_id": "2609.12404v1", "label": "Table 1"}],
        },
        "qa-v2-005": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "Trajectory SimPO achieves 52.98% %T with 76.5 teacher calls. Trajectory SimPO + Query Gate achieves 50.00% %T with 55.5 teacher calls.",
            "required_facts": ["SimPO 52.98% %T, 76.5 calls", "SimPO + Query Gate 50.00% %T, 55.5 calls"],
            "numerical_targets": [
                {"value": "52.98", "unit": "percent", "condition": "SimPO %T", "absolute_tolerance": "0.1"},
                {"value": "76.5", "unit": "calls", "condition": "SimPO teacher calls", "absolute_tolerance": "0.1"},
                {"value": "50.00", "unit": "percent", "condition": "SimPO + Query Gate %T", "absolute_tolerance": "0.1"},
                {"value": "55.5", "unit": "calls", "condition": "SimPO + Query Gate teacher calls", "absolute_tolerance": "0.1"},
            ],
            "source_regions": [{"paper_id": "2609.05513v1", "label": "Table 1"}],
        },
        "qa-v2-006": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "Gemini 2.5 Flash without SGV has Acc 68 and Bias 27; with SGV it has Acc 80 and Bias 12 (+12 Acc, -15 Bias).",
            "required_facts": ["Without SGV: Acc 68, Bias 27", "With SGV: Acc 80, Bias 12"],
            "numerical_targets": [
                {"value": "68", "unit": "score", "condition": "Gemini 2.5 Flash no SGV Acc", "absolute_tolerance": "0"},
                {"value": "27", "unit": "score", "condition": "Gemini 2.5 Flash no SGV Bias", "absolute_tolerance": "0"},
                {"value": "80", "unit": "score", "condition": "Gemini 2.5 Flash SGV Acc", "absolute_tolerance": "0"},
                {"value": "12", "unit": "score", "condition": "Gemini 2.5 Flash SGV Bias", "absolute_tolerance": "0"},
            ],
            "source_regions": [{"paper_id": "2507.11662v3", "label": "Table 1"}],
        },
        "qa-v2-007": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "'find_and_open' is defined as 'Locate an element or subpage and open it', while 'find_and_click' is defined as 'Locate an element and click it'.",
            "required_facts": ["find_and_open: Locate an element or subpage and open it", "find_and_click: Locate an element and click it"],
            "source_regions": [{"paper_id": "2604.08516v1", "label": "Table 1"}],
        },
        "qa-v2-008": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "Actions include goto, mouse_click, mouse_drag_and_drop, scroll, hover_at, keyboard_type, etc. Spatial coordinates are normalized to [0, 100] during training.",
            "required_facts": ["Five valid actions listed", "Spatial coordinates normalized to [0, 100]"],
            "source_regions": [{"paper_id": "2604.08516v1", "label": "Table 3"}],
        },
        "qa-v2-009": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "SteP uses human-designed detailed policies for each website, so it is not comparable with other autonomous methods without human involvement and is set apart for reference.",
            "required_facts": ["Human-designed detailed policies", "Not comparable with autonomous methods"],
            "source_regions": [{"paper_id": "2506.06698v1", "label": "Table 1"}],
        },
        "qa-v2-010": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "NOT_FOUND is used for element selector failure (does not match a valid page element), while WRONG_STATE is used for element state failure.",
            "required_facts": ["NOT_FOUND for selector mismatch", "WRONG_STATE for invalid element state"],
            "source_regions": [{"paper_id": "2603.20340v3", "label": "Table 1"}],
        },
        "qa-v2-011": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "Query Gate decides when to call the teacher (budget/uncertainty-driven gating), while Turn Selection selects which specific student turns are used for gradient updates.",
            "required_facts": ["Query Gate controls teacher calls", "Turn Selection selects training turns"],
            "source_regions": [{"paper_id": "2609.05513v1", "label": "Table 1"}],
        },
        "qa-v2-012": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "CERoffline has an Average SR of 33.4%, while CERhybrid reaches 36.7%. CERoffline replays frozen trajectories while hybrid blends offline replay with online rollouts.",
            "required_facts": ["CERoffline Average 33.4%", "CERhybrid Average 36.7%", "Offline vs online blend"],
            "numerical_targets": [
                {"value": "33.4", "unit": "percent", "condition": "CERoffline Average SR", "absolute_tolerance": "0"},
                {"value": "36.7", "unit": "percent", "condition": "CERhybrid Average SR", "absolute_tolerance": "0"},
            ],
            "source_regions": [{"paper_id": "2506.06698v1", "label": "Table 1"}],
        },
        "qa-v2-013": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "GPT-5 (T) has the highest accuracy with SGV at 86%. SGV generates an independent grounding rationale before verifying outcomes, mitigating agreement bias.",
            "required_facts": ["GPT-5 (T) highest Acc: 86%", "Independent grounding rationale reduces agreement bias"],
            "numerical_targets": [
                {"value": "86", "unit": "score", "condition": "GPT-5 (T) SGV Acc", "absolute_tolerance": "0"}
            ],
            "source_regions": [{"paper_id": "2507.11662v3", "label": "Table 1"}],
        },
        "qa-v2-014": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "AutoEval averages 46.7 steps whereas AWM requires 5.9 steps (a difference of 40.8 steps). AWM achieves this by indexing and reusing abstracted workflow trajectories.",
            "required_facts": ["AutoEval 46.7 steps", "AWM 5.9 steps", "Step difference 40.8", "Reusing abstracted workflows"],
            "numerical_targets": [
                {"value": "46.7", "unit": "count", "condition": "AutoEval steps", "absolute_tolerance": "0"},
                {"value": "5.9", "unit": "count", "condition": "AWM steps", "absolute_tolerance": "0"},
                {"value": "40.8", "unit": "count", "condition": "Step reduction", "absolute_tolerance": "0.1"},
            ],
            "source_regions": [{"paper_id": "2409.07429v1", "label": "Table 1"}],
        },
        "qa-v2-015": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "On MiniWoB, ACE reaches 89.4% vs Retry 87.3%. On WebShop, ACE reaches 59.0% vs Retry 45.0%. The asterisk marks within-task failure-only adaptations.",
            "required_facts": ["MiniWoB: ACE 89.4% vs Retry 87.3%", "WebShop: ACE 59.0% vs Retry 45.0%", "Asterisk marks within-task failure-only adaptations"],
            "numerical_targets": [
                {"value": "89.4", "unit": "percent", "condition": "ACE MiniWoB SR@6", "absolute_tolerance": "0"},
                {"value": "87.3", "unit": "percent", "condition": "Retry MiniWoB SR@6", "absolute_tolerance": "0"},
                {"value": "59.0", "unit": "percent", "condition": "ACE WebShop SR@6", "absolute_tolerance": "0"},
                {"value": "45.0", "unit": "percent", "condition": "Retry WebShop SR@6", "absolute_tolerance": "0"},
            ],
            "source_regions": [{"paper_id": "2609.12404v1", "label": "Table 1"}],
        },
        "qa-v2-016": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "Red bars correspond to 'DOM-Q-NET+Goal Attention (Ours)'. It consistently achieves the highest success rate across most tasks, often near or at 100%.",
            "required_facts": ["DOM-Q-NET+Goal Attention (Ours)", "Highest success rate / outperforms baselines"],
            "source_regions": [{"paper_id": "1902.07257v1", "label": "Figure 3"}],
        },
        "qa-v2-017": {
            "reference_status": "source_annotated",
            "answer_kind": "answer",
            "expected_answer": "Vertical axis unit is 'Success Rate %' (0 to 100). Exact numerical success rate values are not printed on the individual bars.",
            "required_facts": ["Success Rate %", "Exact values not labeled on bars"],
            "source_regions": [{"paper_id": "1902.07257v1", "label": "Figure 3"}],
        },
        "qa-v2-018": {
            "reference_status": "source_annotated",
            "answer_kind": "abstain",
            "expected_answer": "Measured kilowatt-hour (kWh) electrical power consumption is not reported in Table 1 or the paper. The table reports task success rates and step counts.",
            "required_facts": ["Energy consumption in kWh is not reported"],
            "source_regions": [{"paper_id": "2409.07429v1", "label": "Table 1"}],
        },
        "qa-v2-019": {
            "reference_status": "source_annotated",
            "answer_kind": "abstain",
            "expected_answer": "Table 2 of MolmoWeb reports trajectory counts, step counts, and mixture ratios, but does not report monetary API dollar costs for the Fara dataset.",
            "required_facts": ["API dollar cost not reported in Table 2"],
            "source_regions": [{"paper_id": "2604.08516v1", "label": "Table 2"}],
        },
        "qa-v2-020": {
            "reference_status": "source_annotated",
            "answer_kind": "abstain",
            "expected_answer": "No, pooling success rates from CER Table 1 and VRL-Bench Table 1 is invalid. The papers use different environments, trial budgets (VRL-Bench SR@6 vs standard WebArena SR), and evaluation protocols.",
            "required_facts": ["Pooling is invalid / distinct benchmarks and evaluation setups"],
            "source_regions": [{"paper_id": "2506.06698v1", "label": "Table 1"}, {"paper_id": "2609.12404v1", "label": "Table 1"}],
        },
    }

    (v2_dir / "questions.json").write_text(json.dumps({"questions": questions}, indent=2) + "\n")
    (scoring_dir / "tasks.json").write_text(json.dumps({"tasks": tasks}, indent=2) + "\n")
    (scoring_dir / "answer-references.json").write_text(json.dumps({"protocol": "source-qa-answer-references-v2", "answers": answers}, indent=2) + "\n")

    manifest_v2 = {
        "protocol": "source-qa-freeze-v2",
        "questions_count": len(questions),
        "questions_sha256": file_sha(v2_dir / "questions.json"),
        "tasks_sha256": file_sha(scoring_dir / "tasks.json"),
        "references_sha256": file_sha(scoring_dir / "answer-references.json"),
        "sources_sha256": file_sha(v2_dir / "sources.json"),
        "status": "frozen_before_predictions",
    }
    (v2_dir / "manifest.json").write_text(json.dumps(manifest_v2, indent=2) + "\n")
    print("Frozen fresh v2 benchmark:", json.dumps(manifest_v2, indent=2))


if __name__ == "__main__":
    main()
