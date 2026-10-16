# Final paired source QA

The frozen forty-question evaluation is complete. **Text-only RAG recovered 15/40 requested targets; the structured-dispatch workflow recovered 13/40.** These include six safe refusal decisions in each workflow. Among34 answerable questions, the results are 9/34 and 7/34. This is a negative end-to-end result: the structured workflow does not outperform the text baseline.

| Category | Questions | Text RAG | Structured dispatch |
| --- | ---: | ---: | ---: |
| Numerical | 12 | 1 | 1 |
| Method explanation | 8 | 6 | 6 |
| Method property + measurement | 6 | 2 | 0 |
| Chart, text input only | 8 | 0 | 0 |
| Unsupported requests | 6 | 6 | 6 |

Inputs and settings were frozen after twenty development questions and before evaluation predictions. Development exposed schema, source-row membership and transposed-layout failures; operation-specific schemas and metadata memberships were added before the final freeze. The initial and later development outputs remain in `artifacts/source-qa-final-v1/`. The final run retains 39 completed predictions and one citation/output-validation failure; there was no replacement of that failed case or retuning against final answers.

Both methods use the same actual exact P05 retrieval (eight chunks restricted to declared papers), genuine Qwen embeddings, and the existing `qwen36-35b-a3b` text answer adapter. Structured dispatch additionally tries source-only metadata translation using `qwen35-397b-a17b`, then the calibrated source composition planner. Other questions reuse the identical text answer; missing source tables and unsupported contracts clarify. This evaluates that dispatch policy, not a stronger multimodal answer generator. Inference receives no answer references, categories, task IDs or scoring locators.

Only one final question reached a source-table execution. Its fixed column scan, simple explicit-row probe and cost-selected late projection agreed on numerical cells, but **all fail the complete question**: the translator guessed a semantic property from AgentHER-MJ-X's name without supplying method evidence. It returned 26.5 but not the requested source-grounded cross-model-judge condition. A focused production-server guard now routes method-evidence questions away from numerical-only translation. The frozen failure remains; that guard has a regression test, not a new held-out accuracy claim.

The single case's execution times were0.162ms fixed,0.384ms simple and0.490ms cost-selected, plus0.408ms planning. Alternative execution order and concurrent inference make these diagnostic microtimings. They establish **no source-QA latency advantage**. Fixed/simple/cost comparisons on this question are not separate accuracy observations; their numerical equality cannot establish semantic correctness. The completed large frozen physical studies supply the planner's performance evidence.

Main failures are missing table coverage, narrative retrieval substituting another experimental condition, excessive clarification, unsupported semantic attribution, chart data absent from text, and citation/response errors. Structured dispatch loses two answers text RAG could supply (WebPilot and WebRouter) by refusing before using their method passages. Even a larger language model did not solve missing input coverage.

The metric is requested-target recovery and safe refusal, **not complete-answer faithfulness**. The per-question [JSON review](source-qa-final-v1.json) retains extra unsupported statements, an incorrect figure locator, and an `insufficient=false` flag on a correct snapshot refusal. All results are Codex-reviewed against separately published source annotations, not independent human gold. The forty curated questions support descriptive paired findings, not a broad accuracy estimate. No human review was required to finish.

Figure-assisted results are evaluated separately in [the paired scientific chart study](scientific-chart-final-v1.md). They must not be added to the text-only baseline as if the input condition were identical.
