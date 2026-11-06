# Final delivery plan

Agreed November 5, 2026; updated November 6. This records delivery scope, decisions and outcomes; older plans/results remain reference material.

## Scope and decisions

- Final collection: **80 natural-language questions: 30 numerical, 25 chart/visual, 25 semantic/text**. This replaces the oversized collection as the primary presentation workload; preserve the earlier results as development evidence.
- Numerical coverage: lookups, filtered extrema/top-k, counts/missingness, means/grouping, differences/ratios, and semantic retrieval followed by linked numerical evidence. All numerical source populations and units must be supported.
- Chart coverage: several distinct chart patterns, with explicitly labeled **stored-metadata** and **metadata + original image** questions. Do not claim a question requires pixels when the answer is already fully present in metadata. Source images remain available for citations.
- Text coverage: narrow method explanations, figure context, and broad discovery. Broad discovery can return separate papers; **cross-paper numerical comparisons/pooling are deferred**.
- Six primary route candidates: **N_POST, N_ORDER, P05, P06, P05_POST, P06_POST**. Preserve N_SCAN as a reference baseline; retire or hide P05_SCAN/P06_SCAN from the primary demonstration if measurements confirm they add no useful winning regime.
- Demonstrate meaningful populations for the useful routes, rather than forcing rotation. Working target: at least four returned answer operations per primary route and no single route above roughly 55% of returned answer operations. These are workload-design targets, not runtime quotas. If unsupported, report the shortfall and its cause.
- Include equivalent-query-family crossover examples when feasible: indexed numerical alternatives, subset/global semantic search, and subset/global linked retrieval. Compiler scope must match the user's request; the estimator cannot use expected winners or QA answers.
- Curate for source support, operator/visual variety and real route opportunities, then **freeze questions and references before the final run**. Keep all frozen outcomes, including failures. Label this a curated demonstration, not a blind corpus-wide accuracy claim.
- Keep DeepSeek/inference.net for query-time roles. No ingestion/model/embedding rebuild unless a specific blocking issue justifies it.
- After backend/workload work, deliver a sleek visual teaching dashboard: one question box, three initial examples, browsable remaining examples, answer/evidence, simplified compiled query, animated backend flow, candidate estimates and chosen route. An optional comparison checkbox runs equivalent eligible routes and reveals observed times/output agreement. Never label the selected route fastest without measuring alternatives.
- Distinguish predicted DB time, observed DB time, planning, LLM/end-to-end latency, and extra comparison-mode work. Show misses honestly. Source metadata and raw diagnostic details stay behind progressive disclosure.
- Preserve keyboard access, readable contrast, reduced motion and responsive layouts. Follow existing PRODUCT.md and the Impeccable product guidance; use the existing frontend stack.
- Simplify obsolete interfaces/files only after checking dependencies. Do not delete scientific inputs, frozen results, or useful reference operators.

## Milestones and commits

### M1. Freeze the delivery contract and inspect coverage

Write this plan; inventory usable existing questions/references and real route opportunities. Prepare a draft of 80 questions with category, operation/chart pattern, source references and chart evidence mode. Identify backend blockers without running paid batches.

Checkpoint: exact 30/25/25 counts; no cross-paper comparison questions; clear six-route/reference policy. Commit the plan and candidate-workload milestone.

### M2. Make the workload and route choices real

Fix only specific source-scope, evidence-mode, route-selection or comparison-trace issues needed by the final workload. Retain cost-based selection and compatible estimator bindings. Measure bounded alternatives with cached vectors; verify equal outputs. Select supported questions that expose genuine different cost regimes. Freeze the 80-question collection and its expected answers before final inference.

Checkpoint: document actual route coverage and any unmet targets, with no ID-to-route overrides. Use focused contract/operator tests and a small smoke sample. Commit the backend/workload milestone.

### M3. Run and report the final evaluation

Run one frozen 80-question engine/text-only-RAG comparison using matching references/provider and existing evaluation machinery. Include route distribution, complete/partial/wrong/unanswered results, costs and latency. Assess estimator ranking with measured equivalent alternatives; separate local replay and ordinary live choices. Use a few controlled mock/operator crossover checks if needed, not a second huge QA collection.

Checkpoint: no selective removal/retry based on the final score. Report chart metadata versus image modes separately and state limitations. Commit final measured results.

### M4. Build and verify the presentation UI

Use the frozen questions and real backend outputs. Show simplified compiled operations, source crops/rows, candidate cost bars, chosen route, optional actual alternative measurements and an understandable process animation. Label post-response trace playback as playback unless real progress events exist. Keep the default screen calm, with details expandable.

Checkpoint: browser smoke checks for one numerical, one chart and one semantic example; comparison mode; error/empty state; narrow viewport; reduced motion and keyboard navigation. No hundreds of duplicative UI tests. Commit UI and concise README updates.

## Orchestration and verification rules

Root coordinates integration and owns this plan, final evaluation and reporting. Luna subagents at maximum reasoning get explicit non-overlapping file ownership and narrow acceptance criteria. They preserve concurrent edits and do not run unapproved paid/full inference batches or change credentials. UI implementation follows backend/workload finalization; read-only UI preparation may happen earlier.

Use existing saved source/evaluation data first. Run only tests that verify changed behavior, one final benchmark per frozen version, and the stated UI smoke cases. If an experiment fails to improve the stated metric, preserve the evidence and change direction instead of repeatedly rerunning it. Commit after each major milestone.

## Progress

- M1 complete. Frozen collection has 30 numerical, 25 chart and 25 semantic questions. Charts include 8 stored-metadata and 17 image questions. Numerical coverage includes 8 linked requests, split between paper-scoped and corpus-wide retrieval.
- M2 complete with the v1 coverage shortfall recorded. Scope handling, metadata answering, comparison traces and compatible cost bindings are implemented. The original run used all six routes, with P05 at 53/97 selected traces; P05_POST and P06_POST had 2 and 3 uses. Routing remains cost based.
- M3 complete for the original v1 paired run. It produced 66/80 complete engine answers and 37/80 complete passage-only RAG answers. All outcomes were retained. Its offline replay found 89/97 fastest choices and 93/97 within 20%, with equivalent outputs throughout. See [the preserved v1 report](results/final-demo-v1.md).
- M4 complete. Dashboard supports three featured examples, browsing all questions, cited evidence, compiled query, trace replay and optional measured alternatives. Browser checks covered numerical, chart, semantic, measured comparison, Enter submission and a 390px viewport. Empty submission is browser constrained. Reduced-motion handling and error rendering were inspected in code, without an additional induced network failure or OS reduced-motion test.
- Verification used focused tests and syntax/contract checks. The independent final review agent hit its usage limit. Root completed a focused integration review instead.
- Remaining limitations are recorded in the final report. The 90% complete-answer aspiration and minimum-four-use hybrid-route targets were not achieved. These results do not establish blind generalization or an end-to-end speedup.

## Accuracy follow-up, November 6 — complete

The same frozen 80 questions, source references, model, provider and grading rubric were evaluated with the updated engine. The v1 text answers and judgments were validated against their original manifest and reused; their time and cost figures remain historical. The engine produced fresh v2 answers and judgments. Original v1 files remain intact.

- Overall engine results: **71/80 complete (88.8%)**, 3 partial, 3 wrong, 3 unanswered. Chart results improved from 19/25 to **23/25**; semantic results improved from 22/25 to **23/25**. Numerical results remained **25/30**: 21/22 direct calculations and 4/8 linked-measurement requests.
- All six primary routes appeared in 101 selected answer operations. P05 handled 56/101 (55.4%); P05_POST had 3 uses, below the target of four, while P06_POST had 6.
- The offline replay found equivalent outputs for all 101 operations, chose the fastest eligible route on 93/101, and was within 20% on 97/101. Median absolute time error was **7.91 ms** and median percentage error was **399.2%**. The compatible estimator was reused without retraining; replay does not establish an end-to-end speedup.
- Limitations remain: the 90% complete-answer aspiration was not reached, linked-measurement completeness remains weak, route-use targets are not runtime quotas, and the curated workload does not establish blind generalization.

See the [v2 results report](results/final-demo-v2.md) for category, timing, cost, route and estimator details. The passage-only comparison values in that report are reused from v1, not newly inferred.

## Presentation refinement, November 6 — complete

Current documentation centers on the focused 80-question set and v2 measurements. Obsolete status summaries were replaced with current pointers. Frozen result artifacts retain their original contents. The dashboard uses a restrained slate/blue-teal palette, clearer button states and reduced-motion-aware transitions. Evidence filters show cited text, source values and inline table/figure crops, with full-size links and expandable context. Browser checks covered chart/text evidence, tables, filters, route comparison, keyboard navigation and a 390px layout. Narrow tables scroll horizontally to preserve numeric readability.
