# M2: evidence records and question blueprint

Recorded 2026-10-17. **M2 complete; M3 source/context and M4 table ingestion now implemented separately.** This defines and validates the proposed design. It does not parse papers again, build indexes, activate a new query engine or publish model-generated evidence.

Read the [revamp plan](revamp-plan.md), [selected cohort](revamp-pilot-cohort.md) and [migration ledger](revamp-migration-ledger.md) together. Scope remains 15 pilot papers, with WebVoyager, AutoWebWorld and WALT as the first implementation slice. No new query language or SQL frontend.

## Deliverables and authority

- [Executable contracts](../src/evidence_planner/revamp/contracts.py), isolated from the live application. Existing `models.py` and runtime imports are unchanged.
- [Portable evidence schema](../data/revamp/contracts-v1/evidence.schema.json) and [operation-blueprint schema](../data/revamp/contracts-v1/query.schema.json).
- [Three source-bound design examples](../data/revamp/contracts-v1/fixtures/), with original PDF/document/crop hashes and source-cell/text references.
- [Question allocation and scoring policy](../data/revamp/contracts-v1/question-blueprint.json), [26 public development drafts](../data/revamp/contracts-v1/questions-development.json) and [scoring-only operation/source blueprints](../data/revamp/contracts-v1/scoring/development-blueprints.json).
- [Design checkpoint manifest](../data/revamp/contracts-v1/manifest.json) binds these files, validation code and dependency audit.

`evidence-v3-design1` is an explicit design version, separate from active `engine-v2` storage. The fixture envelope is deliberately limited to `design_fixture_not_ingested`. Individual record definitions are the starting point for implementation; a production-ready publication envelope and adapter belong to M3–M6 and must be versioned. Valid JSON/schema conformance is not evidence acceptance.

The exported JSON schemas describe structural types. Cross-record links, decimal normalization and operation semantics also require the Python validators; a JSON-schema-only check does not reproduce all acceptance rules.

## Records and relationships

| Records | Essential content and relationships |
| --- | --- |
| Paper | Pinned version/ID, title, original PDF path/hash, page count, real/synthetic origin |
| Anchor | Paper/page, top-left PDF-point rectangle, raw document/hash/ref, optional cell index/word IDs, crop path/hash and anchor granularity |
| Provenance | Extraction method, input hash, model/prompt/settings bindings for VLM output; explicit hand-constructed design examples |
| Region | Original caption, optional source-corrected label, visual kind, raw detection and parent link; preserve mismatches |
| Table, column, row, cell | Continuations, grid status, hierarchical headers/labels, spans, raw cell text and footnote-anchor references |
| Configuration | Actual method/backbone and settings; never assign a paper's method properties to every baseline it reports |
| Context | Reporting regions, benchmark and condition map; unknown controls remain null |
| Metric | Named quantity, unit and higher/lower/neutral/unknown direction |
| Measurement | Cell/point owner, configuration/context/metric, exact token and decimal representation, result identity and conflict links |
| Panel, axis, series, point | Panel identity, axes/scales/units, metric-to-axis mapping, legend/style/condition, sampling state and coordinates |
| Passage | Original text references, section path, source anchors, role and related regions; not just an overview/caption |
| Figure node/edge | Named components and supported relationships within one source region; no inferred invisible edges |
| Assertion | A linked subject, atomic predicate, true/false/unknown, source anchors, provenance and pending/source-checked support state |
| Coverage | Sample/partial/unsupported/annotated-target status, explicit numerator/denominator and distinct source-completeness audit binding |

All source-bearing records identify their paper, anchors, provenance and candidate/source-checked/unresolved/rejected state. Cross-record validation rejects dangling IDs, mismatched paper ownership, unrelated cell rows/columns, incompatible chart axes and several false completeness/normalization claims. The contract does not verify that a semantic assertion or figure edge is true; source review/publication policy must establish that later.

Canonical records remain separate from searchable representations. Proposed FAISS documents are typed `passage`, `table_row`, `chart_series`, `figure_description` or a split child, with source entity/parent IDs, content hash and representation version. The source entity stores complete context even when an embedding input is bounded. Retain raw model responses and unchecked narratives as provenance/candidate artifacts; never automatically index them as supported findings.

## Numerical, uncertainty and missing-data rules

1. **Preserve the printed token and decimal string.** `$ 57.10` retains both its original token and `57.10`; do not round-trip scientific data through a Python float. Coordinate rectangles and similarity scores have different numerical roles.
2. **Normalize only explicitly known units.** Initial conversions are ratio↔percent and milliseconds↔seconds, plus identity conversion. Keep the exact factor and normalized string; reject unsupported conversions. A value between 0 and 1 does not establish a ratio unit.
3. **Distinguish missing causes.** `source_blank`, `not_reported`, `unreadable` and `not_extracted` are different. A failed extraction is not a source-reported absence. Missing is not zero; count questions must specify which population/state is counted.
4. **Chart estimates are approximate source values.** A visual estimate requires a positive declared absolute tolerance in the source axis units. A printed label is separate. Store uncertainty tokens and their known/unknown meaning; absent error bars do not establish zero variance. Do not invent dense curve points or treat fitted extensions as observations.
5. **No equality-based deduplication.** Equal scores can be legitimate different results. Preserve source claim IDs; use reviewed same-result links only when the source establishes the relationship. Conflicts remain separate claims rather than an averaged replacement.

When a query allows visual estimates, propagate their error bounds through unit conversion and arithmetic. Overlapping intervals may leave the best series unresolved; exact retrieval of stored estimates does not prove an exact scientific winner. A denominator interval containing zero prevents a reliable ratio. These execution rules belong to later operators, not this schema-only milestone.

For the future ordered numerical index, choose a bounded exact domain: normalized decimals representable as signed 128-bit integers at scale 9. Inclusion requires exact representability and range checks. Records outside that domain remain stored and use a Decimal/rational scan; never silently round to fit an index. This is a design decision, **not an implemented new key codec**. Existing float64 keys remain valid only for their historical contracts.

Sum and difference use exact decimal/rational arithmetic. Means and ratios may be nonterminating: retain an exact rational result and a separately rounded display value, with the rounding rule shown. Percentage-point change is subtraction on percent values; relative-percent change divides by an explicitly ordered baseline. Refuse division by zero. Grouping includes relevant conditions and units; an unweighted mean of configuration scores is not pooled task accuracy. Missing groups/values report contributing and excluded counts. DISTINCT uses typed canonical identity/value fields, with null handling explicit.

## Compatibility and publication

A source reporting region is not automatically a compatible scientific comparison population. Verified scopes declare required conditions, which are fixed and which intentionally vary, member contexts and supporting anchors. All required values must be known; fixed values and benchmarks must match. Examples of conditions include task set, split, evaluator, protocol, maximum steps, backbone, modality and training/inference settings. Which may vary depends on the comparison question, not a universal hard-coded list.

The examples publish **no verified cross-paper comparison scopes**. Copied baseline numbers can support reporting links without becoming independent experiments. Arbitrary source strings such as "unknown" must be resolved to null in the ingestion adapter, not treated as verified controls.

Future publication gates: complete response and schema checks → source/row/header/axis attribution → unit/condition checks → source-linked support review → per-record acceptance ledger → index membership checks → atomic ready generation. Model agreement is insufficient. Exact operations are complete over their eligible stored population; PDF extraction completeness remains a separate claim. Unknown units/owners may be retained as unresolved records but cannot enter exact numerical execution.

## What the three examples demonstrate

| Paper | Design example | Boundary preserved |
| --- | --- | --- |
| WebVoyager | One evaluator/backbone cell with decimal `57.1`, hierarchical column path and a real method paragraph | No substitution of human/starred results or collapse of evaluator and backbone |
| AutoWebWorld | One `$ 57.10` stage-cost cell, dual-axis panel with four series and a real paragraph | Metric/axis/style/grounding links; no guessed y-values or implied completed curve extraction |
| WALT | Original merged cell text `34.9 36.4-4.3%`, diagram component examples and a real method paragraph | Multiple results in one raw cell stay unresolved; **zero executable numerical measurements** are manufactured from it |

These are hand-constructed schema examples, explicitly labeled as such. Literal cells/passages are checked against the pinned raw document, and source files/hashes are verified. This demonstrates source binding and round-trip preservation, not autonomous extraction quality. Figure components remain candidate interpretations; no new VLM was called. Region-level anchors are not advertised as precise point/series geometry.

Do not seed pilot indexes from these design fixtures or scoring blueprints. M3–M6 must construct evidence from the pinned source adapter and question-independent ingestion; a matching design example is not a successful extraction run.

## Question blueprint and input separation

The pilot starts with the **26 existing development drafts**: 7 easy, 13 medium, 6 hard, across all eight families and all 15 papers. Add only for concrete coverage gaps. The user superseded the assistant-chosen 120-question quota and 80/40 split; no fixed total is required. Discuss the full 100-paper evaluation later. The blueprint/manifest revision records this change; original M2 remains at Git checkpoint `2fa2d7f`.

There are **26 natural-language development drafts now**, covering every family and all 15 papers. They include SUM, grouped mean plus counts, counting missing entries, DISTINCT sizes, percentage-point differences, chart exceptions, diagram relationships and broad semantic search. Paired multi-metric questions have separate numerical subqueries so success rates and steps cannot be merged. Source-region mappings, required checks and operation blueprints live only under `scoring/`; public inputs contain question text, a logging ID and the development label. IDs must not select a route.

Examples include:

- "What is the total cost across the four construction stages listed in AutoWebWorld's stage-cost breakdown?"
- "On which ToolQA categories does BAGEL perform worse than zero-shot despite a higher overall average?"
- "Find pilot papers that describe building reusable browser tools and checking that those tools work."
- "Which distinct model sizes are reported in ShowUI's zero-shot grounding comparison, and how many known sizes are there?"

The typed `QuerySpec` is an **operation blueprint**, not a public language, completed resolver or executor. It makes population, metric/unit, filters, grouping, arithmetic operands, semantic requirements, approximation and completeness explicit. It rejects an exhaustive numerical answer over a semantic shortlist and several silently ignored operation fields. M7 will resolve real entity IDs, compile predicates/subqueries and enforce physical eligibility; those are not implemented here.

Numerical/semantic answer references for these drafts are **pending M9**; source/operation blueprints are not gold answers. Source-first questions remain even if ingestion misses their evidence. No separate confirmation set is currently authored or reserved. If fresh confirmation questions are later useful, hash their wording and source/answer references before tuning/prediction, keeping paraphrases/shared evidence in one split where possible. All pilot papers have prior project exposure; later confirmation is not an independent unseen-paper benchmark.

Initial scoped targets are frozen in the blueprint: 95% annotated printed-target recovery, 90% target attribution, 85% requested-evidence recovery and 80% of evaluable planner choices within 20% of the fastest eligible total local path. Actual annotated targets, per-chart tolerances and timer-floor treatment must be fixed before prediction. These are goals, not measured outcomes. Preserve failures and disclose subsequent tuning.

## Verification and stop

Run `.venv/bin/python scripts/validate_revamp_design.py` and the contract tests. Validation checks schema snapshots, source hashes/literal references, three JSON round trips, cohort references, public/scoring separation and actual draft family/difficulty counts against the revised coverage policy. Negative tests cover missing/float values, wrong normalization, dangling ownership, merged-cell promotion, wrong chart axes, unknown comparison controls, unsupported completeness, absent assertion subjects and invalid query populations/operands.

Checkpoint verification: **179 tests passed**, including 21 new contract cases; Ruff passed. Design/schema/source validation and unchanged baseline runtime activation also pass. These are code/source-binding checks, not new extraction, relevance or answer-accuracy measurements.

M2 verification above is historical. M3/M4 results and the current stop point are recorded in the [revamp plan](revamp-plan.md). M4 reuses the decimal `Value` contract and stages source-linked cells, configurations and interpretation contexts in its own versioned candidate envelope; these are neither design fixtures nor published runtime records.
