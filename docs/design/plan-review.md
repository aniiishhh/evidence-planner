# Plan review and reference commitments

> **Historical design record.** This file preserves planning decisions and earlier checkpoint statements. For current behavior, results and remaining work, start with [the handoff](../AGENT_HANDOFF.md) and [implementation status](../implementation-status.md). Do not treat old “next step” text as a new instruction.

Review date: October 14, 2026. Implementation is active; see [current status](../implementation-status.md) for executed checks and measured development results. No new architecture-blocking question remains. This is a review of the current design, fixture/schema and roadmap; it does not certify unimplemented components or measured performance.

## Goal, sources and scope

Build a useful completeness-aware research-evidence query engine for a database implementations class. One implementer; no assumed deadline. Keep roughly 100 real papers, 50K realistic mock observations, RocksDB, FAISS, several relevant execution methods, measured cost estimation and reproducible evaluation.

Reviewed the [master design](master-plan.md), [implementation roadmap](implementation-roadmap.md), [method/cost contract](../pilot/query-methods-and-costs.md), [schema](../pilot/schema.md), [SQL schema](../../schemas/pilot.sql) and existing reference-checker behavior. Earlier PDF reviews are recorded in [research notes](research-notes.md). The M0 reference is useful development data but does not prove automatic extraction quality or production-engine behavior.

Out of initial scope: model training, arbitrary diagram-to-graph reconstruction, distributed execution, a new general-purpose database optimizer and universal semantic completeness. Preserve all twelve candidate physical plan families as staged applicability/measurement tasks; do not demand that every plan be useful for every query.

## Reference-use matrix

| Reference | Committed use | Milestone/output | Explicit boundary |
| --- | --- | --- | --- |
| Docling | Primary automatic document/table/text extraction and figure inventory | M1/M2 raw structured outputs, source-linked records and extraction report | Its output is not inherently correct or exhaustive. |
| PyMuPDF | Page/crop rendering and coordinate mapping | M1/M2 traceable PDF crops | Coordinates and rotations require testing. |
| ChartQA | Bounded chart extraction and chart-QA evaluation | M3 fixed dev/evaluation subsets; M9 separately reported results | The underlying tables/answers are for scoring, not model extraction input. Scientific charts need a separate evaluation. |
| DePlot | Bounded chart-to-table baseline against Voyager vision candidates | M3 same-crop comparison, quality/runtime/failure report | Pin/check its own model/runtime. No verified Voyager endpoint is assumed. Concrete deployment failure must be recorded if it cannot run. |
| AxCell | Adopt cell roles and explicit method/dataset/metric/value/context linking | M2 documented concept-to-schema mapping | Full original pipeline is a conditional experiment, not a mandatory production dependency or a baseline already reproduced. |
| ACORN | Motivate selectivity and vector/filter-correlation experiments | M6/M7 workload design and related-work comparison | We are not claiming an ACORN implementation. |
| RAG | Implement text-only end-to-end QA baseline | M5/M9 fair corpus/model/input conditions | Also compare structured fixed plans so extraction benefits are not attributed to optimization. |
| FAISS / RocksDB | Core execution/storage components | M4–M8 implementation, counters and benchmarks | Integration and library usage do not by themselves establish a research result. |
| Voyager models | Interpretation, embeddings, predicates and presentation | M1 checks, M3/M5 model selection, cached runs | Confidence and exact execution are distinct from factual correctness. |

## Findings, ordered by importance

### High: one table/reporting group is not one controlled experiment

**Problem:** the v0 evaluation-context row deliberately represents a source reporting scope. Its rows can include externally reported baselines, unknown evaluator settings or changed task populations. Reusing it as a production comparison key would allow invalid averages, rankings and materialized summaries.

**Change:** M1 now separates reporting groups from verified comparison scopes and defines duplicate-result identity. Cross-paper comparisons require relevant known controls; source-local reports remain available but explicitly labeled. At the twenty-paper checkpoint, measure compatible-group populations and unresolved settings before bulk ingestion.

**Acceptance:** equal benchmark names or task counts alone never establish equivalence; one source table cannot silently confer compatibility; strict summaries reject unresolved membership/controls. About 100 papers is a corpus target, not proof of a global leaderboard.

### High: evaluation labels require independence

**Problem:** Codex-created expectations, model-extracted records and the same model's scoring can share mistakes. Scanning those records proves execution consistency only. The current 17 passing reference/guard checks also do not establish that a future general validator handles unseen queries.

**Change:** Anish agreed to independently inspect a sample. Review is optional and non-blocking under the latest user direction. Prepare three-to-five crop/answer items only when useful and convenient; proceed without a reply. Keep raw sources, reviewer corrections, split, label provenance and disagreement records. Dataset-provided ChartQA tables are separate scoring references. Exercise unseen contract/edge-case queries when implementing the engine.

**Acceptance:** report human-reviewed/model-reviewed/dataset labels separately, expand review when sample errors show a pattern, and never call all 60 QA questions independently verified based on a sample. The 20-table/10-chart audit target remains; human review coverage is an explicitly measured subset unless expanded.

### High: a broad solo build can lose its database focus

**Problem:** extraction, chart understanding, natural-language translation, twelve plan families, a cost model and a polished product are substantial combined work. Nineteen logical tables and many methods are design aids, not measures of sophistication.

**Change:** establish a working table-based exact/hybrid engine before expanding chart coverage or polishing the explorer. Keep DePlot to a bounded extraction comparison. Maintain all planned method experiments sequentially; adaptive switching, additional parsers, multimodal embeddings and full AxCell reproduction require a measured reason.

**Acceptance:** M2 errors do not block table-based M4 development; each physical plan has applicability/correctness tests; the report leads with engine behavior and measured tradeoffs. No fixed completion estimate is justified before the M1/M2 throughput checks.

### High: the planner may have little choice in some regimes

**Problem:** exact Flat vector-first searches still perform broad vector work, and repeated expansion can repeat it. Filter-first may dominate. Caches win only suitable repeated workloads. Artificially forcing every method to win would undermine the evaluation.

**Change:** measure crossovers early and accept dominance as a result. Keep numerical access, semantic/numerical ordering, join fan-out and ANN quality constraints as distinct optimization questions. Compare with a strong best-fixed and simple-rule baseline.

**Acceptance:** exact plans are compared only under the same ranking/answer contract; approximate retrieval reports recall; the planner may simplify to one method in a measured regime. Speedups and low regret remain hypotheses until evaluated.

### Medium: benchmark design could overstate validity

**Problem:** 40 held-out QA questions are a modest accuracy sample. A 50K corpus can fit in memory and synthetic duplication can create unrealistic locality/easy ANN. Repeated executions are not independent semantic test cases.

**Change:** distinguish source-QA evaluation from the much larger seeded engine/cost workload; hold out templates/seeds; audit distributions, unique-vector ratio and fan-out. Report CPU/memory and any verified I/O behavior accurately. Keep simulated embeddings separate from genuinely embedded text checks.

**Acceptance:** report denominators and label strata, paired errors and uncertainty; avoid universal significance/scalability claims; verify synthetic conclusions on a genuinely embedded subset. Do not quietly inflate the required 50K target to manufacture a result.

### Medium: extraction quality and query optimization can be confounded

**Problem:** comparing structured evidence with text-only RAG measures multiple changes at once. ChartQA tables or source-audit answers accidentally entering model input would leak the answers. DePlot versus a vision model can also be confounded by different downstream reasoning.

**Change:** run extraction-only, query-translation, semantic-predicate, physical-execution and end-to-end evaluations separately. Hold downstream parsing/arithmetic fixed for chart extraction comparisons. Keep ground-truth files outside extraction inputs. Use identical validated records for optimizer ablations.

**Acceptance:** report parser-only/repaired/manual layers separately and identify which component caused every reported difference. A helpful end-to-end result is not automatically an optimizer speedup.

### Medium: deployment and cost-model assumptions remain untested

**Problem:** source availability is not a working endpoint or compatible package. Multiple indexes/caches consume memory, remote models can change and queue latency can dominate a local speed difference. Original AxCell inputs differ from a PDF-first workflow.

**Change:** M1 owns package/endpoint checks, hardware budget and reproducible replay. Treat DePlot as a separate compatible runtime when needed. Pin source/model revisions where possible; cache responses and request settings. Calibrate local operators separately and state the planner objective as wall time under correctness/quality and memory constraints.

**Acceptance:** estimate unavailable costs honestly; include planning/index/cache maintenance overhead; measure inference retries/queueing separately; do not charge indicative Voyager prices as actual user billing or assume a dedicated reranker exists.

## Requirement traceability

| Requirement/decision | Coverage | Readiness |
| --- | --- | --- |
| DB implementation focus; useful planner | M4/M5/M7/M8; exact references, valid-plan properties and regret | Ready to implement, performance unproven |
| Approximately 100 real papers | M2/M6 collection, failure and comparison-group reports | Target retained; compatible density unproven |
| 50K complex, realistic mock observations | M6 hierarchy/distribution/expected-result audits | Target retained; generator unimplemented |
| Use Docling and source crops | M1/M2 | Planned, no extraction run yet |
| ChartQA and DePlot | Explicit M3 experiments with isolated scoring data | Planned; runtime/quality checks pending |
| AxCell and ACORN | M2 concept mapping; M6/M7 workload/related work | Research use explicit; full reproductions conditional |
| RAG and stronger controls | M5/M9; identical-data fixed-plan comparisons | Planned |
| All relevant candidate query methods | P01–P12 and J1/J2/J3 staged in M4–M8 | No runtime results yet |
| Appropriate cost estimates | Instrumentation from M4; calibration/test split and objective in M8 | No coefficients fitted yet |
| Trustworthy evidence and abstention | M1 contracts, M2 provenance, M3 audit, M4/M5 validity | Fixture demonstrates cases only |
| Independent review | User agreement; M3 packet, M9 label-stratified reporting | Sample agreed, not yet performed |
| Reproducible final output | Immutable generations, cached replay and M9 rebuild | Planned |

## Decisions, questions and readiness

The user has agreed to an independent review sample. No further decision about language, deadline, team size or technology scope is needed now; those preferences are already recorded. Dataset composition, parser settings and model quality are discoverable pilot questions, not reasons to repeatedly ask the user to design the implementation.

**Verdict:** the design is feasible as a staged implementation and empirical study, with the conditions above. It is ready for M1/M2. It is not yet evidence that the full project will achieve high extraction accuracy, cross-paper numerical coverage or query speedups. Revisit the plan after the five-paper automated extraction and the twenty-paper comparison-density review.

## Primary sources checked for the reference additions

- [ChartQA](https://github.com/vis-nlp/ChartQA): dataset structure includes images, QA and underlying tables. Keep extraction inputs distinct from scoring material and retain official development/test boundaries where used.
- [Google DePlot](https://huggingface.co/google/deplot): chart-to-table model and direct model-loading example. A compatible implementation can be tested locally; hosted availability is not assumed.
- [AxCell implementation](https://github.com/paperswithcode/axcell) and [paper](https://aclanthology.org/2020.emnlp-main.692/): original pipeline/data and runtime requirements motivate explicit conceptual use and conditional full reproduction.

This review applied the PRD gap-planning checklist and preserved the existing roadmap rather than adding another competing build plan.
