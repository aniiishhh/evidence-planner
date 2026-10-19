Current mixed-answering work: read [repairs and measured limitations](mixed-evidence-repair-v3.md). The earlier 85%/95% mixed-answering scores used a permissive grader and are historical. New source-query checks are development regressions, not a new held-out accuracy claim.

# Results

## Current measured studies

| Study | Report |
| --- | --- |
| Current estimator replay | [Full route replay and calibration](estimator-choice-v2.md) · [JSON](estimator-choice-v2.json) · [fresh forward timings](estimator-choice-v2-forward.json); improved time estimates, retained route ordering, and explicit pause-state limitations |
| Latest paired improvement | [Fresh engine/RAG comparison](accuracy-routing-v2.md) · [JSON](accuracy-routing-v2.json) · [route audit](accuracy-routing-audit-v2.json); numerical 57/60, original-core 245/283, curated NL showcase 46/50 |
| Prior overall results | [283-question report](../overall-results.md) · [machine-readable results](overall-results-v1.json); fresh non-chart answers and final curated chart set, with separate estimator studies |
| Chart metadata pilot | [Two charts, three models, structured interpretation and prose audit](chart-metadata-v1.md); Gemma leads this small development test; no production activation |
| VLM ingestion pilot | [Four source regions, first-pass results and format diagnostics](vlm-quick-v1.md); small development comparison, not a general model ranking |
| Numerical/hybrid planner | [Evaluation](planner-evaluation-v1.md) · [route audit](routing-audit-v1.md) |
| Vector exact/approximate planning | [Evaluation](vector-evaluation-v1.md) |
| Numerical cache/summary reuse | [Evaluation](reuse-evaluation-v1.md) |
| Threshold/range/difference operators | [Evaluation](analytical-evaluation-v1.md) |
| Source composition | [Development calibration and live demonstrations](source-table-composition-v1.md); no held-out composition speedup claim |
| Final source answering | [Paired QA](source-qa-final-v1.md); text 15/40 versus structured 13/40 requested targets |
| Final scientific charts | [Paired chart results](scientific-chart-final-v1.md) |
| Method evidence | [Configuration links](configuration-method-links-v1.md); unknown decisions remain unknown |
| Source annotations | [Answer references](source-answer-references-v1.md) · [reference validation](source-reference-validation-v1.md) |
| Delivery | [Audit](final-delivery-audit-v1.md) · [isolated rebuild](isolated-rebuild-v1.json) |

Reports' adjacent JSON files retain case details and input hashes. Exported plots are in [figures/](figures/). Frozen files remain at their original locations so model activation and replay do not break.

## Development and failure evidence

Keep these when investigating a particular issue; do not interpret them as later final results:

- [Vector ordering repair](vector-scoring-repair.md), [statistics read-amplification fix](statistics-layout.md), and the measurement-boundary correction documented in the [reuse report](reuse-evaluation-v1.md).
- [Scientific chart runtime failure](scientific-chart-development-attempt1.md) and [four-figure development comparison](scientific-chart-development-v2.md).
- [Initial text-RAG development evaluation](source-qa-text-rag-development-v1.md).
- [Source-cell linking](source-cell-linking.md), [damaged-grid grounding](pdf-table-grounding-development-v1.md), and [geometric publication](geometric-source-publication-v1.md).
- [Source-shaped mocks](source-shaped-mock.md), [schema/scaling audit](schema-and-scaling-audit.md), and [UI cleanup checkpoint](ui-cleanup-v1.md).

The remaining dated/hash-named JSON files are bound development diagnostics, annotation records or preserved attempts. They are retained as evidence, not competing project-status documents. Raw runs and failed attempts also remain in local `artifacts/`.
