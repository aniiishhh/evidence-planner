# Evidence ingestion and query integration revision

Precursor recorded 2026-10-17. **The [revamp plan](revamp-plan.md) is now the current forward plan.** It expands to a 12–15-paper pilot and explicitly drops the optional SQL/query-language proposal below. Preserve this document as rationale and a record of the prepared ten-region inputs, not an instruction to implement SQL or repeat the old model comparison. The central contribution remains extracting, storing and efficiently querying useful research evidence.

## Decisions and current state

Keep the existing RocksDB/FAISS engines, physical operators, cost-fitting framework, source provenance and natural-language dashboard. The engine has not been retired. Extend the evidence schema and integrate dispatch, publishing new immutable generations and adapters.

Current gaps: whole-table/figure summary embeddings; incomplete structured measurements; chart interpretation primarily at question time; description-only mock vectors; a mixed-QA evaluator that calls the answerer directly rather than the full dispatcher. Exact neighbor agreement is not a relevant-evidence or numerical-completeness result.

User priorities: accurate parsing/pre-interpretation; source numbers and useful metadata in RocksDB; meaningful evidence vectors in FAISS; database-level operators and optimizer/estimator demonstrations; measured VLM improvements; aligned mocks; natural-language entry and an optional query language. Synthesis is downstream and evaluated separately.

## Evidence contracts and storage

Preserve PDFs/hashes, Docling JSON/grids, PDF-word IDs/coordinates, captions and source crops. Use Docling for structure and a native VLM to interpret regions with their captions/local context. Reuse `grounded_tables.py`, `grid_roles.py`, `geometric_tables.py` and `grid_publication.py`. Schema conformance or literal token presence does not prove correct attribution.

Store source-linked entities for:

- Region: paper/page, kind, caption, bounding box, crop hash, extractor/model/prompt versions and status.
- Table/row/column/cell: header paths, row/configuration labels, spans, footnotes, source word/cell IDs and missing cells.
- Measurement: original printed token, parsed decimal, unit/scale/factor, uncertainty, metric/direction, configuration, benchmark/split/protocol and source links.
- Chart panel/axis/series/point: legend identity, axis labels/units/scales, x/y/category, printed versus estimated values, extraction method and coverage. Dense curves may be sampled; do not claim every original point was recovered.
- Coverage/compatibility: known versus unknown conditions, reporting versus verified comparison scopes, accepted/rejected/pending records and reasons.

Unknown is not zero. Unresolved ownership, units, log/dual axes or legends remain explicit. Model confidence is not a calibrated probability. Exact vector search and approximate source values are independent properties; queries must explicitly allow visually estimated values when appropriate.

RocksDB holds authoritative entities, relations, postings, ordered/covering measurements and statistics. Crops remain linked files; JSON snapshots support rebuilds. Preserve raw decimals and use Decimal/rational arithmetic. Define decimal-safe index ordering before claiming arbitrary-precision numerical ordering; existing float-backed indexes cannot silently inherit that stronger claim.

Publish a new generation. Initially adapt only compatible accepted measurements into existing Observation/query contracts. Store uncertain/unsupported evidence without forcing it into exact numerical execution. Preserve old generations and results.

## FAISS representation

Keep actual paper passages. Add row vectors containing caption/header paths/configuration/conditions/cells, and series vectors containing panel/axes/legend/conditions/points or trend descriptions. Link vectors to complete records. Split large units deterministically, preserving parent IDs and context.

Pin one text embedding model for queries and these textual representations; retain filterable metadata in RocksDB. Image embeddings are optional, not necessary for querying interpreted rows/series. Similarity never proves a method capability or an exhaustive numerical answer.

## Query engine and physical choices

Natural language and optional SQL compile to one typed representation: operation, population/scope, projection, predicates, grouping/deduplication, unit policy, ordering/limit, semantic policy, coverage and approximation contract. Reject ambiguity and unsupported operations without dropping conditions.

Do not make a semantic top-k shortlist the population for an exhaustive numerical query. Scientific comparisons require known compatible conditions; a benchmark name alone is insufficient. Return eligible/examined counts and completeness over published records separately from original-PDF extraction coverage.

Reuse five strategy families: full scan; metadata-first (including restricted vector search); ordered/covering numerical access; global/partitioned vector access; numerical/semantic joins. P01-P12 remain implementation alternatives where eligible, with source-composition operators retained. Cache/summary candidates require matching complete state. Compare equivalent query contracts, never unrelated outputs or a desired winner distribution.

Recalibrate changed representations using scans, postings, seeks, fetches, vector comparisons/build/load, join work, grouping/distinct and materialization. Time planning and hydration. Separate model/API cost from local query performance; report ingestion build time/space and repeated-query amortization.

## Database operations and query syntax

Already implemented: filters, ordering/top-k, count/sum/mean/min/max, ranges/pages, differences, covering indexes, selected semijoins and numerical reuse. Configuration-distinct hybrid ranking exists; it is not general DISTINCT.

Prioritize projection/late materialization, typed DISTINCT/COUNT DISTINCT and GROUP BY aggregates. Compare hash aggregation/distinct with ordered streaming where applicable. Retain nested-loop/hash join choices and work counters. Define grouping conditions/units, null semantics and duplicate-result identity first. Equal values from different legitimate results are not duplicates. An unweighted mean of reported scores is not pooled task accuracy.

Recommend a small read-only SQL subset rather than a new language ecosystem. Keep natural language default. SQL provides reproducible meaning and EXPLAIN/EXPLAIN ANALYZE for teaching. A parser may provide syntax/AST; our engine owns validity, optimization and execution. Do not send production queries to SQLite as an execution substitute.

Example proposed syntax, not executable yet:

```sql
SELECT configuration_id, MAX(value) AS best_value
FROM measurements
WHERE reporting_group = :study
  AND metric_id = 'success'
  AND unit = 'percent'
GROUP BY configuration_id
ORDER BY best_value DESC
LIMIT 5;
```

Start with SELECT/FROM/WHERE, supported comparisons, projection, ORDER BY/LIMIT, existing aggregates and EXPLAIN. Add DISTINCT/GROUP BY only with tested operators. Bound joins to declared evidence/configuration relations. Defer arbitrary SQL, writes, subqueries and UDFs.

## VLM choice: measured extraction, not parameter count

Checked official Voyager documentation and live capabilities on 2026-10-17. Snapshot: `artifacts/evaluation/evidence-ingestion-revision/voyager-model-capabilities-2026-10-17.json`.

| Model | Role/availability |
| --- | --- |
| qwen3-vl-32b | Existing native vision/schema baseline |
| qwen36-27b | Native vision/schema candidate; superiority unmeasured |
| gemma4-31b-it | Native vision/schema candidate; small historical chart results are not a general ranking |
| qwen38-27b | Vision, but no advertised native response-schema enforcement |
| glm-4-5v | Deprecated; lacks native schema support here; avoid a new production dependency |
| qwen35-397b-a17b | Text-only here, not a direct visual extraction upgrade |

Fix models/settings, temperature zero, explicit reasoning, adequate output budgets and truncation checks. Use bounded sections/crops, source/context/model/prompt/schema/settings cache keys, and record served model/reasoning/add-ons. Re-render small crops from original PDFs where needed. Run inexpensive structural checks before inference; retry unresolved regions, not the whole corpus. Broader reprocessing follows measured pilot results.

## Milestones and acceptance

### M0: prepared pilot and schema design

Prepared six tables and all four available chart regions from existing development references, sorted by paper ID/index. No historical evaluation regions were selected. Source/crop hashes and scoring bindings are frozen in `artifacts/evaluation/evidence-ingestion-revision/`. Input bodies contain original source data, not answer references. `pilot-inputs.json`, `pilot-scoring-bindings.json`, and `pilot-manifest.json` separate extraction from scoring. Status: inputs prepared, inference not run.

First implementation: versioned region/row/series/measurement contracts, null/coverage/estimate semantics, immutable publication descriptors and round-trip/provenance tests. Keep current runtime working during migration.

### M1: question-independent VLM ingestion pilot

A targeted four-region comparison has now run: [results and format diagnostics](results/vlm-quick-v1.md). Qwen3.6-27B is the leading candidate after explicit format follow-ups; difficult native structured-output failures and reference errata are preserved. This targeted task test does not complete the ten-region question-independent ingestion milestone or establish full-corpus quality.

A subsequent [two-chart metadata test](results/chart-metadata-v1.md) favors Gemma for chart structure/qualitative metadata: 88/88 typed checks versus 84/88 for each Qwen model. Free prose was reviewed separately and includes unsupported Qwen claims. Treat Gemma metadata plus Qwen3.6 numerical extraction as a candidate staged configuration to test, not an activated pipeline. Source-linked development examples are saved; corpus/index publication remains unchanged.

Implement the region/context adapter and bounded structured extraction. Compare the three declared models on identical ten-region inputs. Measure printed-value or predeclared visual-tolerance recovery, header/series/condition attribution, units, unsupported assertions, annotated-target coverage, failures/truncations, latency and tokens. References cover selected targets, not necessarily complete tables/series. Optional small human disagreement review does not block development or turn agent annotations into independent gold.

Retain failures. Select a measured configuration or justified region-kind fallback; do not choose by synthesis scores. Expand source coverage after identifying failure classes. Full-corpus ingestion must be resumable/staged.

### M2: publish evidence and row/series indexes

Build new RocksDB entities, accepted-measurement adapters, evidence vectors and metadata indexes. Verify hashes/source links/cell identity/index membership. Test targeted source queries before scaling; preserve unresolved units/conditions and completeness qualifications.

### M3: integrate operators and deterministic query entry

Use the same typed query layer for natural language and supported SQL. Main end-to-end evaluation must exercise numerical, semantic, hybrid and source composition, rather than calling only MixedEvidenceAnswerer. Add DISTINCT/GROUP BY/projection incrementally. Code arithmetic operates on source records. Return structured evidence before optional synthesis.

### M4: align mocks and recalibrate

Generate fictional rows, chart panels/series/points and matching descriptions with the same schemas/templates as real ingestion. Preserve units/conditions/nulls/result identity/conflicts and declared chart-estimate errors. An operator benchmark does not require 50K rendered images; use a separate rendered subset if evaluating VLM ingestion. Keep nested 1K/10K/25K/50K sizes and separate development/evaluation seeds. Reuse generator mechanisms; preserve description-only workloads as historical results.

Freeze new workloads before fitting. Check exact grouping/distinct/join/numerical outputs against independent SQLite/Decimal references, separately from relevance. Fit calibration only; changed indexes cannot silently inherit old cost/quality activation.

### M5: evidence-first evaluation and dashboard

Separate extraction/attribution, relevant-evidence precision/recall, numerical/coverage correctness, estimator/regret/local performance and optional synthesis scorecards. A FAISS-neighbor oracle is only an operator check. Use development data for debugging and a freshly frozen confirmation workload for modified retrieval; never call tuned historical tests untouched.

Compare scan/fixed/simple/cost choices on identical contracts. Include planning/materialization/build/load/reuse state and losing cases. Show p50/p95, examined rows/vectors and prediction errors. No artificial routing quotas. Show observed costs only for executed alternatives unless explicitly running a comparison.

Dashboard priority: source rows/series, conditions and coverage, then execution/cost details, then optional explanation. Primary success is correct, efficient source-data retrieval and processing.

## Sources and status boundary

Proposal: `Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf`, especially Sections 2, 4 and 6. Existing limits: `docs/method-applicability.md`. Current failures: `docs/results/mixed-evidence-repair-v3.md`. Voyager: https://docs.rc.asu.edu/ai/api/chat.

This is a plan and prepared input cohort, not an implemented replacement engine, model upgrade, corpus rebuild or new accuracy result. No model inference was performed for this new pilot during preparation.
