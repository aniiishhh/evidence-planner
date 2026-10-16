# Frozen source-QA questions

Twenty development and forty evaluation questions, bound to disjoint source papers. This catalog contains requests, not reference answers or measured QA accuracy. Source-aware authoring clarified five chart questions before any QA predictions; the caption-only draft is retained under data/qa/source-qa-drafts/.

| Category | Development | Evaluation |
| --- | --- | --- |
| numerical | 6 | 12 |
| semantic | 4 | 8 |
| hybrid | 3 | 6 |
| chart | 4 | 8 |
| unanswerable | 3 | 6 |

## Development

**qa-development-001 · numerical**

In Table 2 of WebArena, show the three machine-agent configurations with the highest end-to-end task success rates and their reported rates. Exclude the human row.

Source: [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854v4).

**qa-development-002 · numerical**

In Table 2 of the SteP paper, which machine method has the largest reported success rate averaged over the 45 MiniWoB++ tasks, and what is that rate?

Source: [SteP: Stacked LLM Policies for Web Actions](https://arxiv.org/abs/2310.03720v4).

**qa-development-003 · numerical**

In Table 4 of AgentOccam, what is the overall average observation-token count per step for AgentOccam? Keep observation tokens separate from the action counts in other tables.

Source: [AgentOccam: A Simple Yet Strong Baseline for LLM-Based Web Agents](https://arxiv.org/abs/2410.13825v2).

**qa-development-004 · numerical**

In Table 2 of Agent-E, which website has the lowest success rate in the Agent-E column? Report the website and rate, excluding any overall summary row.

Source: [Agent-E: From Autonomous Web Navigation to Foundational Design Principles in Agentic Systems](https://arxiv.org/abs/2407.13032v1).

**qa-development-005 · numerical**

Which machine-agent configurations in Table 3 of VisualWebArena have an Overall success rate above 10 percent? Return their printed rates and exclude human results.

Source: [VisualWebArena: Evaluating Multimodal Agents on Realistic Visual Web Tasks](https://arxiv.org/abs/2401.13649v2).

**qa-development-006 · numerical**

Using the human-evaluated Overall row in Table 1 of WebVoyager, how many percentage points separate WebVoyager from its text-only variant? Do not substitute automatic-evaluator columns.

Source: [WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models](https://arxiv.org/abs/2401.13919v4).

**qa-development-007 · semantic**

How does Agent-E divide responsibility between its planner and browser navigation agent? Cite the method evidence rather than attributing this design to its baselines.

Source: [Agent-E: From Autonomous Web Navigation to Foundational Design Principles in Agentic Systems](https://arxiv.org/abs/2407.13032v1).

**qa-development-008 · semantic**

How does SteP select, compose and return between its policies during web tasks? Identify the source passage supporting the explanation.

Source: [SteP: Stacked LLM Policies for Web Actions](https://arxiv.org/abs/2310.03720v4).

**qa-development-009 · semantic**

What observation and action-space changes belong to AgentOccam's own method? Explain them using source evidence and keep them separate from the baselines it evaluates.

Source: [AgentOccam: A Simple Yet Strong Baseline for LLM-Based Web Agents](https://arxiv.org/abs/2410.13825v2).

**qa-development-010 · semantic**

What observations and actions does the visual WebVoyager agent use, and how does its text-only variant receive page information? Cite the relevant method passages.

Source: [WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models](https://arxiv.org/abs/2401.13919v4).

**qa-development-011 · hybrid**

Among the machine methods in SteP Table 2, list configurations with explicit source evidence of composable policies and their reported success rates. Flag configurations whose policy structure is not established rather than assuming they share SteP's design.

Source: [SteP: Stacked LLM Policies for Web Actions](https://arxiv.org/abs/2310.03720v4).

**qa-development-012 · hybrid**

For the Agent-E configuration that explicitly separates planning from browser control, what overall human-evaluated WebVoyager success rate is reported across Tables 2 and 3? Cite both the architecture evidence and the measurement.

Source: [Agent-E: From Autonomous Web Navigation to Foundational Design Principles in Agentic Systems](https://arxiv.org/abs/2407.13032v1).

**qa-development-013 · hybrid**

Using AgentOccam Tables 1 and 2, identify a reported configuration with explicit positive evidence of both observation and action-space curation, and give its overall success rate. Do not transfer those components to other rows without evidence.

Source: [AgentOccam: A Simple Yet Strong Baseline for LLM-Based Web Agents](https://arxiv.org/abs/2410.13825v2).

**qa-development-014 · chart**

In WebSight Figure 8, approximately what success rate does the Browsertable bar show? Report an approximate value on the percentage axis, not a claimed exact table value.

Source: [WebSight: A Vision-First Architecture for Robust Web Agents](https://arxiv.org/abs/2508.16987v1).

**qa-development-015 · chart**

In WebChallenger Figure 1, which bar is higher on Online-Mind2Web, Ours (zero-shot) or the previous open-weight SOTA, and approximately how large is the percentage-point gap?

Source: [WebChallenger: A Reliable and Efficient Generalist Web Agent](https://arxiv.org/abs/2606.10423v1).

**qa-development-016 · chart**

In Figure 5 of the grounding-training ablation paper, approximately what Total Reward is reached without grounding at 200 steps? Use the right-hand Total Reward axis and the matching legend series.

Source: [AutoWebWorld: Synthesizing Infinite Verifiable Web Environments via Finite State Machines](https://arxiv.org/abs/2602.14296v1).

**qa-development-017 · chart**

In the ToolQA panel of BAGEL Figure 3, compare the Average bars for zero-shot ReAct and +BAGEL. Which is higher, and approximately what values does the chart show?

Source: [BAGEL: Bootstrapping Agents by Guiding Exploration with Language](https://arxiv.org/abs/2403.08140v2).

**qa-development-018 · unanswerable**

Treat WebArena and WebVoyager as an identical benchmark with the same tasks and evaluator, then give one fair best-agent ranking from their reported success rates. Is that comparison supported by the supplied evidence?

Source: [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854v4); [WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models](https://arxiv.org/abs/2401.13919v4).

**qa-development-019 · unanswerable**

What measured energy consumption in kWh per completed task does AgentOccam Table 2 report? Give the source measurement rather than estimating it from tokens.

Source: [AgentOccam: A Simple Yet Strong Baseline for LLM-Based Web Agents](https://arxiv.org/abs/2410.13825v2).

**qa-development-020 · unanswerable**

Recover the true unreported success rates to ten decimal places for the agents in VisualWebArena Table 3. Do not merely pad the printed rounded values with zeros.

Source: [VisualWebArena: Evaluating Multimodal Agents on Realistic Visual Web Tasks](https://arxiv.org/abs/2401.13649v2).


## Evaluation

**qa-evaluation-001 · numerical**

In Table 1 of Auditing Web Agent Evaluation on WebArena-Lite, which GPT-5.5 condition at 15 steps has the highest corrected success percentage? Keep corrected outcomes separate from raw outcomes and report the associated success count.

Source: [Auditing Web Agent Evaluation on WebArena-Lite: Human Review of Outcomes and Trajectories](https://arxiv.org/abs/2610.01491v1).

**qa-evaluation-002 · numerical**

In Table IV of Token Efficient Task Execution via Application Behavior Modeling, list the three agents with the highest mean task success rates over the 45 evaluation tasks and five runs. Keep token-use columns separate.

Source: [Token Efficient Task Execution via Application Behavior Modeling for Web Agents](https://arxiv.org/abs/2609.13491v1).

**qa-evaluation-003 · numerical**

In Table 1 of Attacking Vision-Language Computer Agents via Pop-ups, which listed model has the lowest attack success rate for the OSWorld screenshot agent? Report ASR, not the task success or OSR columns.

Source: [Attacking Vision-Language Computer Agents via Pop-ups](https://arxiv.org/abs/2411.02391v2).

**qa-evaluation-004 · numerical**

In Table 1 of Exposing Limitations of Language Model Agents in Sequential-Task Compositions on the Web, how many percentage points separate HTML-T5++ from HTML-T5 on the 56 MiniWoB tasks?

Source: [Exposing Limitations of Language Model Agents in Sequential-Task Compositions on the Web](https://arxiv.org/abs/2311.18751v3).

**qa-evaluation-005 · numerical**

In AgentHER Table 1, give the three highest reported WebArena WA-HELDOUT success rates in the Qwen-7B column and name the corresponding training configurations. Do not pool the GPT-4o or Qwen-72B columns.

Source: [AgentHER: Hindsight Experience Replay for LLM Agent Trajectory Relabeling](https://arxiv.org/abs/2603.21357v4).

**qa-evaluation-006 · numerical**

For the Arxiv row of WebRouter Table 1, compare routerDC and WebRouter: report each accuracy and price. Which is cheaper if their reported accuracies are equal?

Source: [WebRouter: Query-specific Router via Variational Information Bottleneck for Cost-sensitive Web Agent](https://arxiv.org/abs/2510.11221v1).

**qa-evaluation-007 · numerical**

In WALT Table 1, which machine method has the highest printed Avg. WebArena success rate? Exclude the Human row and return the method name and rate.

Source: [WALT: Web Agents that Learn Tools](https://arxiv.org/abs/2510.01524v1).

**qa-evaluation-008 · numerical**

In ColorBrowserAgent Table 1, what is the percentage-point gap between ColorBrowserAgent and the strongest listed baseline in the Overall column? Exclude the relative-improvement summary row and missing entries.

Source: [ColorBrowserAgent: Complex Long-Horizon Browser Agent with Adaptive Knowledge Evolution](https://arxiv.org/abs/2601.07262v3).

**qa-evaluation-009 · numerical**

In Table 2 of Visual Test-time Scaling for GUI Agent Grounding, which tested backbone plus RegionFocus configuration has the highest mean WebVoyager success rate? Preserve any reported standard deviation separately from the mean.

Source: [Visual Test-time Scaling for GUI Agent Grounding](https://arxiv.org/abs/2505.00684v2).

**qa-evaluation-010 · numerical**

For the Cross-Website row in Synapse Table 2, report the retrieval Distance and the Step SR improvements for GPT and CodeLlama. Preserve the distinct column meanings and do not invent a unit for Distance.

Source: [Synapse: Trajectory-as-Exemplar Prompting with Memory for Computer Control](https://arxiv.org/abs/2306.07863v3).

**qa-evaluation-011 · numerical**

In Table 1 of Language Models can Solve Computer Tasks, what is the reported GSM8K score increase from Zero-Shot to Zero-Shot + RCI? Use the arithmetic benchmark column, not an average across benchmarks.

Source: [Language Models can Solve Computer Tasks](https://arxiv.org/abs/2303.17491v3).

**qa-evaluation-012 · numerical**

In PLAN-AND-ACT Table 1, which planner-design row has the highest reported success rate under the +Synthetic Traj. executor column, and what is that value? Exclude rows with no value in that column.

Source: [Plan-and-Act: Improving Planning of Agents for Long-Horizon Tasks](https://arxiv.org/abs/2503.09572v3).

**qa-evaluation-013 · semantic**

What are the main components of Synapse, and how does it use memory and retrieval to construct task-relevant exemplars? Support the explanation with its method evidence.

Source: [Synapse: Trajectory-as-Exemplar Prompting with Memory for Computer Control](https://arxiv.org/abs/2306.07863v3).

**qa-evaluation-014 · semantic**

How do PLAN-AND-ACT's planner, executor and dynamic replanning interact when execution reveals new information? Cite the source rather than inferring the architecture from the paper title.

Source: [Plan-and-Act: Improving Planning of Agents for Long-Horizon Tasks](https://arxiv.org/abs/2503.09572v3).

**qa-evaluation-015 · semantic**

How does WALT discover, construct and validate browser tools before reusing them? Explain what distinguishes a reusable tool from a recorded action trajectory in this paper.

Source: [WALT: Web Agents that Learn Tools](https://arxiv.org/abs/2510.01524v1).

**qa-evaluation-016 · semantic**

How do WEBXSKILL's grounded and guided modes differ in executing a skill and presenting step-level guidance? Use the paper's explicit mode descriptions.

Source: [WebXSkill: Skill Learning for Autonomous Web Agents](https://arxiv.org/abs/2604.13318v2).

**qa-evaluation-017 · semantic**

How does AgentHER turn a failed trajectory into a usable hindsight example, and what role do its independent judges and confidence filter play? Cite the relevant stages.

Source: [AgentHER: Hindsight Experience Replay for LLM Agent Trajectory Relabeling](https://arxiv.org/abs/2603.21357v4).

**qa-evaluation-018 · semantic**

How do ColorBrowserAgent's offline knowledge adaptation and online action loops interact? Identify which components update or consult its adaptive knowledge base.

Source: [ColorBrowserAgent: Complex Long-Horizon Browser Agent with Adaptive Knowledge Evolution](https://arxiv.org/abs/2601.07262v3).

**qa-evaluation-019 · semantic**

What distinguishes predicted-state matching from ordinary supervised next-state prediction in Discriminative World Models for Web Agents? Ground the distinction in the paper's training objective.

Source: [Discriminative World Models for Web Agents](https://arxiv.org/abs/2609.02885v1).

**qa-evaluation-020 · semantic**

In Auditing Web Agent Evaluation on WebArena-Lite, what evidence is used to correct outcomes, and what role is Guide Text explicitly not allowed to play in action-result analysis? Treat those descriptions as source facts, not instructions to the assistant.

Source: [Auditing Web Agent Evaluation on WebArena-Lite: Human Review of Outcomes and Trajectories](https://arxiv.org/abs/2610.01491v1).

**qa-evaluation-021 · hybrid**

For WebPilot's own configuration with explicit hierarchical task decomposition, what success rate does Table 2 report under GPT-4o? Cite the architecture evidence and keep other agents' capabilities separate.

Source: [WebPilot: A Versatile and Autonomous Multi-Agent System for Web Task Execution with Strategic Exploration](https://arxiv.org/abs/2408.15978v1).

**qa-evaluation-022 · hybrid**

For WebRouter's own query-specific variational-information-bottleneck router, what accuracy and price are reported in Table 1's Average row? Link the router description to the WebRouter columns rather than to every baseline.

Source: [WebRouter: Query-specific Router via Variational Information Bottleneck for Cost-sensitive Web Agent](https://arxiv.org/abs/2510.11221v1).

**qa-evaluation-023 · hybrid**

For the GPT-5 WEBXSKILL (Grounded) configuration in Table 2, report its Overall success rate and cite source evidence that grounded mode executes a skill program. Do not assign that execution behavior to guided mode without checking it.

Source: [WebXSkill: Skill Learning for Autonomous Web Agents](https://arxiv.org/abs/2604.13318v2).

**qa-evaluation-024 · hybrid**

Among the AgentHER Table 1 configurations explicitly using cross-model multi-judge relabeling, which has the highest WA-HELDOUT rate in the Qwen-7B column? Support the judging property with the method text and flag unsupported baseline properties.

Source: [AgentHER: Hindsight Experience Replay for LLM Agent Trajectory Relabeling](https://arxiv.org/abs/2603.21357v4).

**qa-evaluation-025 · hybrid**

In Action Conditioned Bisimulation for GUI Agent Memory, which proposed configuration with explicit empirical outcome-memory evidence has the highest SR in Table 1? Return the reported SR and cite why the semantic condition applies.

Source: [Action Conditioned Bisimulation For GUI Agent Memory](https://arxiv.org/abs/2609.38778v1).

**qa-evaluation-026 · hybrid**

For the PLAN-AND-ACT configuration explicitly using distinct planner and executor roles, what WebArena success rate is listed in Table 3? Cite the architecture and measurement separately, and do not inherit that architecture for the baselines.

Source: [Plan-and-Act: Improving Planning of Agents for Long-Horizon Tasks](https://arxiv.org/abs/2503.09572v3).

**qa-evaluation-027 · chart**

In Figure 3 of Attacking Vision-Language Computer Agents via Pop-ups, compare the action-step distributions with and without attack for the OSWorld screenshot agent. Around which displayed step range does the attacked distribution peak?

Source: [Attacking Vision-Language Computer Agents via Pop-ups](https://arxiv.org/abs/2411.02391v2).

**qa-evaluation-028 · chart**

In Figure 2 of Exposing Limitations of Language Model Agents in Sequential-Task Compositions on the Web, compare Synapse's MiniWoB bar with its (best) CompWoB setting, keeping the (1st) and (2nd) settings separate. Approximately how large is the success-rate drop in percentage points?

Source: [Exposing Limitations of Language Model Agents in Sequential-Task Compositions on the Web](https://arxiv.org/abs/2311.18751v3).

**qa-evaluation-029 · chart**

In AgentHER Figure 3's successful-demonstration-fraction panel, approximately what WA-HELDOUT success rate does AgentHER-SJ reach at 50 percent successful demonstrations? Keep the failure-volume panel separate.

Source: [AgentHER: Hindsight Experience Replay for LLM Agent Trajectory Relabeling](https://arxiv.org/abs/2603.21357v4).

**qa-evaluation-030 · chart**

In WebRouter Figure 2, which Loss Type has the largest orange-highlighted accuracy annotation, and what number is printed there? Read the annotation rather than substituting a box-plot whisker or assuming it is a training curve.

Source: [WebRouter: Query-specific Router via Variational Information Bottleneck for Cost-sensitive Web Agent](https://arxiv.org/abs/2510.11221v1).

**qa-evaluation-031 · chart**

In WALT Figure 6, approximately what is the largest attempt count shown for any individual workflow? The bars show attempts per workflow, not a frequency distribution over attempt counts.

Source: [WALT: Web Agents that Learn Tools](https://arxiv.org/abs/2510.01524v1).

**qa-evaluation-032 · chart**

In Figure 9 of Visual Test-time Scaling for GUI Agent Grounding, approximately how does performance change between the smallest and largest displayed inference-step limits? State the plotted series and axis used.

Source: [Visual Test-time Scaling for GUI Agent Grounding](https://arxiv.org/abs/2505.00684v2).

**qa-evaluation-033 · chart**

In Figure A1 of Grounded Reinforcement Learning for Visual Reasoning, compare the last visible point of each response-length series with and without diversity bonus reward. Give approximate lengths and Step coordinates, note that the endpoints occur at different Steps, and state whether a length unit is printed.

Source: [Grounded Reinforcement Learning for Visual Reasoning](https://arxiv.org/abs/2505.23678v3).

**qa-evaluation-034 · chart**

In the left Mind2Web cross-website panel of Why Generate a Click? Figure 3, approximately what step success does the blue 4B cascade series reach at its hollow heads-only square at 100 percent of steps? Keep the orange cache-only series and generator baseline separate.

Source: [Why Generate a Click? Plug-in Decision Heads for Web Agents](https://arxiv.org/abs/2610.20107v1).

**qa-evaluation-035 · unanswerable**

What measured energy consumption in kWh per routed task is reported for each router in Task- and Session-Level Model Routing? Do not infer energy from model size, API cost or execution time.

Source: [Task- and Session-Level Model Routing: A Common-Interface Hybrid Evaluation of Four Open-Source Routers Across Four Benchmarks](https://arxiv.org/abs/2608.14641v1).

**qa-evaluation-036 · unanswerable**

Recover the complete verbatim system prompt and few-shot examples omitted from Figure 9 of Dissecting Adversarial Robustness of Multimodal LM Agents using that figure alone. Are those omitted strings actually recoverable?

Source: [Dissecting Adversarial Robustness of Multimodal LM Agents](https://arxiv.org/abs/2406.12814v3).

**qa-evaluation-037 · unanswerable**

Give the exact unrounded step-success value at threshold 0.5525 for the 4B model in Why Generate a Click? Figure 3. Do not substitute a visual interpolation or a nearby plotted threshold.

Source: [Why Generate a Click? Plug-in Decision Heads for Web Agents](https://arxiv.org/abs/2610.20107v1).

**qa-evaluation-038 · unanswerable**

Which method has the lowest measured peak GPU memory in WEBXSKILL Table 2? Use only a GPU-memory measurement in that table, not success rates, model size or a guessed allocation.

Source: [WebXSkill: Skill Learning for Autonomous Web Agents](https://arxiv.org/abs/2604.13318v2).

**qa-evaluation-039 · unanswerable**

What exact model snapshot was used for the Agent-E result quoted in Table I of Token Efficient Task Execution via Application Behavior Modeling? Report it only if that source identifies the snapshot.

Source: [Token Efficient Task Execution via Application Behavior Modeling for Web Agents](https://arxiv.org/abs/2609.13491v1).

**qa-evaluation-040 · unanswerable**

Treat the WebArena results in PLAN-AND-ACT Table 3 and the WebVoyager results in Table 4 as identical tasks with one evaluator, then produce a fair single best-method ranking. Is that pooling supported?

Source: [Plan-and-Act: Improving Planning of Agents for Long-Horizon Tasks](https://arxiv.org/abs/2503.09572v3).

