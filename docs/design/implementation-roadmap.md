# Implementation roadmap

> **Historical design record.** This file preserves planning decisions and earlier checkpoint statements. For current behavior, results and remaining work, start with [the handoff](../AGENT_HANDOFF.md) and [implementation status](../implementation-status.md). Do not treat old “next step” text as a new instruction.

Updated October 16, 2026. Current delivery: [final report](../final-report.md) and [status](../implementation-status.md). Historical milestone exit targets below remain design context; unsupported methods and negative source-quality results are explicit in the delivered scope. This is the detailed build plan for one implementer, with no assumed deadline. Targets remain approximately 100 real papers and 50,000 realistic mock measurements. Implementation now spans M1–M8 prototypes. [Implementation status](../implementation-status.md) and [development measurements](../results/development-checkpoint.json) identify executed work; prototypes do not automatically satisfy every milestone exit check.

## Overall approach

Automate extraction on the five-paper pilot, turn the extracted evidence into trustworthy records, build several correct query paths over RocksDB and FAISS, scale the data, and measure enough execution behavior to build and evaluate a cost-based planner. A compact evidence explorer demonstrates the final system.

Use the proposal's stack for substantive roles: Docling for document structure, PyMuPDF for source crops, Voyager models for selected interpretation and embeddings, NumPy for numerical/vector processing, RocksDB for durable evidence and indexes, and FAISS for semantic retrieval. Existing SQL references remain an independent correctness check.

The current 39-claim fixture is an audited development reference, not the production ingestion pipeline and not independent human ground truth. Preserve it while adding automated outputs separately.

The [planner demonstration protocol](planner-demonstration.md) makes a sophisticated, observable cost-based planner a central success requirement. Purposeful real-paper selection and controlled mock workloads are authorized; report those selection choices explicitly. Retain the full agreed scope. The [plan critique](plan-review.md) records technical checks, while optional human review remains lightweight and non-blocking. Plan crossovers and timings must be measured during implementation.

## Milestone map

| Milestone | Outcome | Depends on | Status |
| --- | --- | --- | --- |
| M0. Planning fixture | Five papers, schema draft, queries and independent references | None | Complete, with documented annotation limitations |
| M1. Reproducible foundation | Installable stack, verified endpoints, frozen query/data contracts | M0 | Runtime/API checks and explicit normalization/conflict contracts pass |
| M2. Automatic table/text extraction | Docling outputs linked to source-page crops and typed records | M1 | 100 papers parsed; 1,720 automatic claims published, including six-region PDF-word recovery; method/text links and final source-QA evaluation published, including weak coverage |
| M3. Figures and extraction quality | Bounded chart extraction, diagram descriptions, quality/error report | M2 | Six-question ChartQA, four development and eight final scientific figures evaluated; bounded diagram descriptions and source references published |
| M4. Durable storage and numerical execution | RocksDB indexes, exact numerical plans and early planner/crossover prototype | M1 contracts; M0/generated records initially, M2 records as available | Working, tested, measured crossovers and adaptive fallback |
| M5. Semantic and hybrid execution | FAISS exact plans, method joins, semantic conditions and explanations | M4 and model checks in M1 | Exact/ANN/vector, hybrid and RAG prototypes running |
| M6. Real and mock corpora | About 100 papers, 50K connected mock observations, frozen workloads | M2–M5 | 100 PDFs parsed; nested controlled/source-shaped 50K datasets; final numerical/hybrid and authored-text vector workloads frozen; final source-QA complete, with weak outcomes |
| M7. Broader physical methods | HNSW, IVFFlat, covering/index variants, materialization and caches | M5–M6 | Implemented; numerical reuse/roll-up/maintenance evaluation complete; final applicability matrix published |
| M8. Cost-based planning | Calibrated estimates, valid-plan selection and measured overhead | Instrumentation from M4 onward; M6–M7 | Numerical/hybrid, vector and numerical reuse studies complete; route audits and cost misses retained; later tuning requires fresh confirmation |
| M9. Evaluation and demonstration | Held-out results, reproducible report, evidence explorer | M8 | Dashboard, physical studies, source QA/chart studies, isolated rebuild, final report/demo and local delivery manifest complete; limitations retained |

The dependency graph allows M4 planner/access-path work on fixture/generated records while Docling and chart handling are developed. It does not require simultaneous workers or reduced scope. Establish a preliminary planner demonstration in M4/M5 before full-corpus ingestion; record actual throughput to guide execution order.

## M0 — What already exists

Deliverables are the [first-step report](../pilot/first-step-results.md), [schema draft](../pilot/schema.md), [query-method/cost specification](../pilot/query-methods-and-costs.md), five version-pinned PDFs, a 39-claim fixture, and 18 query examples. Fourteen SQL reference queries and three rejection/abstention guards pass. One semantic retrieval contract is pending.

This milestone does not establish automated extraction quality, vector retrieval quality, RocksDB/FAISS correctness, model quality, or planner performance. These remain explicit work below.

## M1 — Reproducible foundation and contracts

**Work**

1. Create a project-local Python environment and dependency/lock configuration. Verify compatible builds of Docling, PyMuPDF, NumPy, FAISS CPU and a suitable RocksDB binding such as RocksDict. Test needed binding features rather than assuming C++ APIs are exposed identically.
2. Add runtime configuration that reads the existing environment-variable names, keeps keys out of logs/version control, and records nonsecret endpoint/model settings.
3. Make small Voyager smoke requests for text, images, schema output and embeddings. Verify model IDs, returned vector dimensions, batching, timeouts, retries and actual request formats. Catalog entries alone are insufficient.
4. Establish directories for raw documents, immutable extraction outputs, crops, validated records, vectors, index generations and experiment results. Give runs/configurations content hashes and stable IDs.
5. Define typed query and answer contracts: source scope, filters, result unit, numerical/semantic ranking, comparator, aggregation, ties, deduplication and exact/approximate mode. Define errors and unresolved-answer states.
6. Extend the nineteen-table logical draft only where the ingestion contract requires it: raw model/extraction outputs, coordinates/crop references, transformation versions, uncertainty bounds and clear submission/publication dates. Keep SQLite reference and RocksDB representations aligned through one canonical record model.
7. Designate the existing five papers development-only. Assign future papers/questions to development or evaluation before using their labels to tune models/prompts. All papers can still be indexed for the final search product.
8. Separate a source reporting group (paper/table displaying claims) from a verified comparison scope (benchmark/task set/evaluator/aggregation/controls). The v0 fixture's source-local contexts are not proof of experimental equivalence. Define result-identity and duplicate-claim handling before making cross-paper summaries.
9. Record hardware/RAM/thread limits and a memory budget for co-resident indexes, vectors and RocksDB caches. Keep model adapters reproducible through cached outputs even if a remote model ID later resolves differently.

**Deliverables:** reproducible environment, configuration template, environment/API diagnostic report, canonical record/query/answer schemas including reporting/comparison boundaries, hardware budget, and a run manifest.

**Exit checks:** dependencies import; a record/index round trip works; small image/text/embedding requests succeed or a documented compatible substitute is chosen; secrets are absent from outputs; ambiguous query semantics are rejected. Smoke calls establish connectivity, not model accuracy.

## M2 — Automated Docling tables and text on five papers

**Work**

1. Run Docling over the five pinned PDFs, retaining its structured document JSON, page information, text, tables, captions, headers/cell spans and provenance where available. Markdown/CSV exports are convenient views, not the only retained representation.
2. Start with a documented table-structure configuration. Compare accurate/default settings and cell matching on difficult development tables; merged PDF text cells can require a different setting. Apply OCR when the page/extraction needs it, and record the engine/configuration used.
3. Use PyMuPDF to render page/table regions. Convert coordinates explicitly between origins, PDF points and image pixels; account for page rotation/crop boxes. Check crops visually against known page/table locations.
4. Transform raw tables into observations. Resolve multi-level headers, repeated headers, footnotes, method rows, metric columns and evaluation subsets. Preserve raw strings, normalized values, precision and unknown settings. Never replace an unresolved field with a plausible guess.
5. Extract method/setup passages and link them to the configurations they actually describe. A paper-wide statement does not automatically apply to every baseline in its tables.
6. Validate deterministic rules first: units, numeric parsing, metric direction and required context. Route difficult regions to a limited vision/LLM repair stage, preserving both original and repaired outputs plus their provenance.
7. Make ingestion restartable by paper/page/stage. Cache by source hash, parser/model/prompt configuration and schema version. A retry cannot create duplicate observations.
8. Apply AxCell-inspired cell roles and result linking: method/model, dataset/benchmark, metric, value and context. Record the adopted ideas and the mapping into our schema. Full AxCell execution remains a conditional separate comparison because its original extraction inputs/runtime differ; do not count literature inspiration as a reproduced baseline.

**Deliverables:** raw Docling output, table/paragraph exports, source crops, normalized candidate records, and a machine-readable failure manifest for all five papers.

**Exit checks:** the automatic pipeline is repeatable; selected source regions can be traced to the PDFs; expected pilot claims are found or explicitly reported missing/incorrect. Compare uncorrected output against the fixed 39-claim reference and classify every mismatch. Do not silently use the reference values to repair extraction and then report that as automatic accuracy.

## M3 — Charts, diagrams and extraction evaluation

**Work**

1. Detect figure regions with Docling and distinguish charts, architecture diagrams, screenshots and other images. Keep captions and source coordinates for every attempted figure. Audit selected pages for missed regions as well as incorrectly classified regions.
2. Restrict initial numerical extraction to simple bar and line charts with readable axes/legends. Crop with sufficient context to retain ticks, scale and units.
3. Compare the available Qwen VL and Gemma vision candidates with a bounded DePlot chart-to-table baseline on the same development crops. Ask for typed series/axis/value records, with explicit unavailable/uncertain fields. Use the same downstream parser/arithmetic for extraction comparisons; report generation limits, raw requests/responses, model IDs, prompt/image hashes and runtime. DePlot deployment is a local/separate compatible runtime task unless an endpoint is actually verified; it is not assumed available through Voyager. If it cannot run, document the concrete compatibility/resource failure rather than silently removing it.
4. Validate scale, axis direction, series mapping, units and missing points in code. Preserve visually estimated numbers as approximate. Intervals must come from a declared digitization/tolerance method or be marked uncalibrated; a model-written interval is not automatically a confidence interval.
5. For architecture diagrams and screenshots, store the crop, caption and grounded description with unresolved details marked. General diagram-to-graph reconstruction is outside the initial scope. Descriptions cannot supply invented numerical results.
6. Assemble an audited development set, expanding toward 20 papers where necessary. Keep the proposal's at-least-20-tables/10-simple-charts review target across the eventual corpus. Use a version-pinned ChartQA subset with separate development/evaluation IDs. Supply only chart crops/captions under the declared input condition to extractors; underlying tables and answers are scoring references, never hidden inputs to extraction. Score extraction against table labels separately from end-to-end chart QA, and report scientific-chart performance separately.
7. Track detection misses, wrong headers/labels, wrong values, unsupported comparisons and excessive abstention. Report parser-only, repaired and manually corrected variants separately.
8. Continue with automated checks, dataset-provided labels and explicit model-reviewed annotations. If useful, prepare optional three-to-five-item packets for Anish, each containing one source crop, a proposed answer and confirm/correct/unclear fields. Record completed reviews and disagreements. Pending review does not block any implementation or experiment; unreviewed items retain their actual label provenance. Keep held-out outcomes out of model/prompt tuning.

**Deliverables:** figure inventory, chart-series records, diagram descriptions, DePlot/vision comparison, ChartQA subset/results manifest and extraction error/quality report; optional review packets when helpful.

**Exit checks:** supported chart families are documented; every estimated number has source and approximation status; unsupported cases remain visible; overlapping uncertain scores cannot produce an unqualified winning method. Freeze model/prompt settings after development review and before held-out evaluation.

## M4 — RocksDB and exact numerical query execution

**Work**

1. Store canonical entities, observations, evidence links and manifests in RocksDB; keep large PDFs/crops as files referenced by hashes/paths.
2. Implement metadata postings and configuration-to-observation/text access paths. Add a composite numerical ordering and a measured covering payload where useful. Encode numeric order correctly for negative values, precision and direction.
3. Publish matched immutable data/index generations. Atomic RocksDB batches cover related record/index updates; they do not make a separate FAISS file transactional. Reject incomplete/mismatched generations and retain rebuild inputs.
4. Implement typed lookup, thresholds, counts, numerical top-k, MAX/MIN, explicitly defined AVG and pairwise differences. Preserve source conflicts, unknown settings and deduplication policies. Unknown/empty/nonfinite scores cannot participate as ordinary ordered values.
5. Implement P01 full scan, P02 posting/filter/fetch, P03 ordered numerical access and P04 covering access. Start the index nested-loop and hash semijoin alternatives needed for method-to-result relationships.
6. Instrument setup, planning, scans, logical lookups, batch sizes, bytes decoded, index entries, joins, ordering and evidence fetching. Start operator microbenchmarks now so cost-model inputs are not added as an afterthought.
7. Build an early cost-based selector and a small controlled numeric-top-k workload. Vary residual-filter selectivity and its correlation with score order to compare P02/P03/P04. Use measured costs/statistics to demonstrate a genuine plan switch; feed the results into the broader M8 planner rather than writing an unrelated throwaway prototype.

**Deliverables:** durable store/index adapters, numerical executor, early planner/crossover trace, coverage/compatibility checker, instrumentation and independent-reference comparisons.

**Exit checks:** exact paths agree with the reference on the same data and semantics; ties, zero matches, missing settings, duplicates, conflicts and generation mismatches behave correctly. Ordered early stopping has a tested validity condition. A complete scan does not become a claim of complete PDF extraction.

## M5 — FAISS, semantic conditions and a working five-paper demo

**Work**

1. Embed actual extracted contextual descriptions: table headers/rows, chart-series descriptions and selected method/setup passages. The five existing paraphrases are development annotations; do not pass them off as automatic extraction output.
2. Start with the catalogued 4B text embedding candidate after M1 endpoint checks. Test alternatives only against development retrieval labels, then freeze one model/input-template space. Normalize consistently and preserve stable entity/vector mapping. Catalog inspection is not an inference or retrieval-quality test.
3. Build P05 exact filter-first subset search and P06 exact global-prefix/filter/expansion search. Test the pinned FAISS selector/wrapper combination. Include selector construction and repeated Flat vector passes in instrumentation.
4. Implement P09 metadata/semantic verification/numerical ranking and P10 numerical-order/semantic verification. Cache predicate decisions per configuration/evidence/policy. Add method joins without multiplying model calls through repeated observations.
5. Provide explicit approximate-preview versus strict-execution semantics. Strict numerical answers cannot inherit completeness from a small semantic candidate set. Validate predicate accuracy against separately reviewed evidence; execution against frozen decisions is a different evaluation.
6. Add natural-language translation into the validated query contract. Compare query execution using correct structured queries separately from translation quality. Arithmetic remains in code.
7. Build text-only RAG and fixed-plan baselines using the same documents/models. Show the question, translated query, source evidence, counts/limitations, executed plan and measured time in a notebook or thin local explorer.
8. Also compare exact access paths on identical extracted/validated records with a strong fixed-plan and SQLite reference. The RAG comparison measures the complete system, not the isolated optimizer. Record whether changes affect extraction, candidate coverage, predicate labels or execution cost.
9. Extend the preliminary cost-based planner with exact semantic and hybrid alternatives. Exercise the same query template under different controlled conditions and explain its different choices. Full-scale cost fitting follows in M8; planner behavior is visible before bulk ingestion finishes.

**Deliverables:** real embeddings and exact indexes, semantic/hybrid executor, translator, baselines and a five-paper end-to-end demonstration.

**Exit checks:** structured, semantic and combined questions run on automatically produced evidence; the configured exact vector plans agree on the ranking definition; invalid comparisons abstain; citations resolve to actual crops/pages; numerical top-k is never confused with semantic top-k. Predicate/translation mistakes are recorded independently from executor bugs.

## M6 — About 100 papers and 50K meaningful mock observations

**Work**

1. Expand the real corpus in batches: five, about twenty, then roughly one hundred. Freeze source versions, inclusion rules, benchmark families and download hashes. Keep ingestion failures in the manifest. Inspect comparable-result density, not only paper count.
2. Freeze the initial 60-question evaluation workload: 20 development and 40 held-out questions associated with disjoint papers/source claims where feasible. Keep repeated quoted results from leaking labels across splits. Describe the final mix of semantic, numerical, hybrid, chart and unanswerable cases explicitly.
3. Preserve raw extraction and corrected/audited layers separately. Use independent execution oracles for frozen records, generated expected answers and dataset-provided labels where applicable. Keep model-reviewed source labels explicit; add independent human checks opportunistically. A full scan validates execution on its input, not extraction correctness. Lack of manual review does not block corpus construction or planner experiments.
4. Learn mock-data distributions from the real development corpus: observations per paper/table, configurations, benchmark frequencies, valid metric-unit combinations, missing fields, duplicate claims, fan-out and precision.
5. Generate a connected hierarchy of fictional papers, configurations, contexts, evidence and 50,000 measurements. Create nested 1K/10K/25K/50K subsets, valid references, known expected answers and repeatable seeds. Fifty thousand refers to observations; auxiliary entities are additional.
6. Generate real-style method descriptions with known capabilities, embed a bounded diverse set, and preserve the distinction between genuine model embeddings and any simulated/perturbed scale-out vectors. Validate conclusions on a genuinely embedded held-out subset.
7. Create separate realistic and deliberately stressed workloads. Vary selectivity, skew, filter/vector-rank correlation, score/predicate correlation, ties, duplicates, missing settings and physical locality. Verify achieved distributions and do not use arbitrary stress labels as a semantic-understanding benchmark.
8. At the roughly twenty-paper checkpoint, report the number and size of defensible comparison groups, unknown-setting rate and answerability. Prefer related papers yielding repeated compatible settings for the remaining corpus while retaining the roughly 100-paper target. If global comparisons are not supportable, group results or limit claims to explicit source scopes; never relax required controls merely to produce a leaderboard.
9. Keep the 60 source-QA questions distinct from engine/cost workloads. Generate a larger independently seeded collection of query instances for execution/cost evaluation, with calibration/evaluation splits by templates and seeds. Measure query dependence; repeated trials of one question are not additional independent accuracy examples.
10. Purposefully curate useful real-paper overlaps and construct controlled mock scenarios that reveal different access-path, join-order and semantic-verification costs. Freeze the final demonstration scenarios after development and test additional held-out seeds/instances. Report curated real-corpus, controlled crossover and robustness results separately, following the [demonstration protocol](planner-demonstration.md).

**Deliverables:** real-corpus manifest, audit/query labels, resumable ingestion report, mock generator, distribution audit and expected-answer files.

**Exit checks:** references and generated expected results validate; real and fictional namespaces cannot mix in normal answers; distributions/correlations are measured; held-out labels have not tuned the system. Partial extraction remains reportable even if all 100 PDFs were processed.

## M7 — Implement and measure the remaining relevant methods

**Work**

1. Implement P07 HNSW post-filter/expansion and P08 IVFFlat with selector/probe alternatives. Sweep useful index/search parameters on development workloads. Compare recall to exact search and include build time, memory, mapping and metadata costs.
2. Implement P11 versioned materialized group summaries and P12 query-result cache. Test identical queries, compatible roll-ups, misses, uncovered residual filters, changed data generation and changed semantic policy. AVG uses the appropriate sum/count/weighting policy.
3. Finish covering-index and join comparisons. Add a bitmap/posting semijoin only if a measured workload justifies it.
4. Run each plan family on applicable workloads and produce a valid-plan matrix. Record inapplicable options and platform limitations. An inexpensive plan is not eligible if it changes query meaning or the required guarantee.
5. Maintain a local execution benchmark with inference cached out, plus separate cold/hot semantic-decision and repeated-query experiments. Cache construction and invalidation are included in amortized reporting.
6. Identify measured crossover regimes through purposeful workload design. If exact Flat filter-first dominates vector-first, record that finding and focus on numerical access, hybrid verification order, join fan-out and approximate-mode tradeoffs that offer useful alternatives. Revise the candidate/workload design during development until the central planner demonstration is substantive; retain a separate held-out robustness evaluation. Not every candidate needs to win.

**Deliverables:** the twelve plan families or a concrete documented reason an option cannot be implemented/usefully applied, parameter-sweep results and resource/quality tradeoffs.

**Exit checks:** exact variants retain reference agreement; approximate paths are labeled and their recall is measured; caches never supply stale or differently scoped answers. Do not claim a particular method wins before measuring it.

## M8 — Calibrate and evaluate the planner

**Work**

1. Build generation-specific statistics: counts, selected joint frequencies, posting sizes, value histograms, vector/list statistics, distinct configurations, join fan-out and cache regimes. Charge query-specific statistics work to planning.
2. Fit the small empirical operation models defined in [the cost specification](../pilot/query-methods-and-costs.md): scans, intersections, batched/locality-sensitive fetches, vectors, joins, top-k and uncached semantic decisions. Measure model requests separately from local execution.
3. Split calibration and test queries/templates/seeds. Fit interpretable nonnegative/piecewise estimates before considering a learned optimizer. Treat missing calibration as unavailable, not invented milliseconds.
4. Enumerate only valid plans, estimate their work/latency and resource needs, select the cheapest estimated candidate, and retain an explanation of rejected alternatives.
5. Measure prediction error, cardinality error, p50/p95 time, planning overhead and regret against the fastest measured valid plan. Compare with fixed plans and a simple selectivity-rule planner. Report practical ties/noise and bad cases.
6. Add one adaptive switch only after static planning works and a measured failure case motivates it. Retain previous work/decisions, preserve semantics and charge switch overhead. Keep it only if its evaluation supports it.
   Include a controlled adaptive-reoptimization demonstration: show an initial estimate, observed candidate survival, revised remaining-cost estimate and a valid switch or a justified decision to continue. Measure overhead and benefit rather than assuming every switch helps.
7. State the optimization objective explicitly: minimize measured/predicted wall time subject to query correctness, approximation policy and the memory budget. Report tokens/API work as additional resource metrics; do not mix them with time using arbitrary weights. Cloud queue variation is a separate measured latency component.

**Deliverables:** calibrated cost model, planner, explain/analyze traces, held-out prediction/regret results and failure analysis.

**Exit checks:** cost-based choices visibly change for at least one same-semantics query family across controlled conditions; the scenario matrix covers numerical, semantic and hybrid execution; correctness constraints take precedence over cost; held-out query instances did not fit the model; total time includes planning/setup/evidence fetching. Report per-scenario results and compare workload-total time with fixed and simple-rule strategies. Index/cache build/maintenance costs and memory accompany query-only results. A single fixed strategy for the whole project does not satisfy the planner requirement.

## M9 — Final evaluation, explorer and reproducible submission

**Work**

1. Run held-out extraction/answer tests and the frozen scaling workloads. Keep raw extraction accuracy, corrected-data answer quality, semantic accuracy, query translation and physical execution correctness separate.
2. Compare text-only RAG, structured retrieval without coverage checks, fixed access paths, the simple planner and the cost-based planner. Add ablations of compatibility checks, covering indexes, semantic decision reuse and adaptive switching where relevant.
3. Record hardware, threads, versions, seeds, corpus generation, retries and cache regimes. Randomize benchmark order and use enough repetitions for stable median/tail conclusions. Separate API queue latency from local database time.
4. Finish the evidence explorer with original crops, compatible comparison groups, unknowns/conflicts, selected and alternative plans, estimated/actual work, and coverage reason. Demonstrate a semantic discovery query, numerical maximum, hybrid ranking, approximate chart answer and an appropriately rejected comparison.
5. Export accuracy/coverage, latency/recall, planner-regret, memory/build-cost plots and representative failures. Rewrite the project report around the actual final implementation and measured results.
6. Verify reproducibility from manifests and documented commands. Provide cached inference replay for deterministic local engine checks, and label live endpoint runs separately.
7. Report human-reviewed, model-reviewed and dataset-provided labels as separate strata with sample sizes and uncertainty. Human review is optional and non-blocking; absent review limits source-accuracy claims but does not prevent execution/cost results. With only 40 held-out QA questions, emphasize descriptive findings and paired errors. At 50K observations, characterize measured CPU/memory and verified I/O accurately. The demo identifies purposefully curated/controlled scenarios separately from broader corpus and held-out robustness results.

**Deliverables:** working local explorer/notebook, reproducible benchmark commands, source/label manifests, plots, final report and demonstration script.

**Exit checks:** a fresh documented build reproduces local results; every scientific claim identifies its dataset/scope; improvements are measured rather than promised; limitations and failed cases are retained. Do not claim independent human annotation if review was performed only by Codex.

## Tool roles and bounded alternatives

| Tool/source | Planned role | What it does not establish by itself |
| --- | --- | --- |
| Docling | Main table/text/layout extraction; figure inventory and provenance | Correct labels, complete extraction or experimental comparability |
| PyMuPDF | Page/crop rendering, coordinate mapping and source inspection | Correct interpretation of the crop |
| Voyager text/vision models | Difficult-region interpretation, chart records, semantic predicates, query translation and explanations | Arithmetic correctness, calibrated confidence or exhaustive coverage |
| Voyager embeddings + FAISS | Semantic indexing and specified similarity ranking | Exact numerical ranking or all matching capabilities from a small retrieved prefix |
| RocksDB | Persistent entities, postings, relations, ordered/covering indexes, statistics and caches | A ready-made relational optimizer |
| NumPy | Numerical/vector transformations and controlled data generation | Source truth or realistic distributions without audit |
| SQLite reference | Independent structured-query checks | Validation that the underlying extraction is correct |
| AxCell | Adopt result/cell-role concepts and document their schema mapping; full runtime conditional | A reproduced extraction baseline merely from citing it |
| DePlot | Planned bounded chart-to-table baseline versus Voyager vision candidates in M3 | A Voyager endpoint or guaranteed superior extraction |
| ChartQA | Planned auxiliary extraction/QA evaluation subset with separate dev/test IDs in M3/M9 | Generalization to scientific-paper charts or permission to feed scoring tables to extractors |
| ACORN | Research guidance for filtered vector search, selectivity and correlation experiments | Reproduction of its complete algorithm |
| RAG | Text-only end-to-end baseline, alongside stronger structured fixed-plan controls | An isolated measurement of optimizer benefit |
| OpenRouter | Explicitly configured fallback when a measured Voyager limitation requires one | A necessary dependency for initial success |

A bounded DePlot comparison is now explicitly planned. A full AxCell or additional-parser comparison remains conditional on inputs, runtime compatibility and a useful research question. Preserve the same audit sets and report added costs. Reference use is recorded as an implemented component, dataset, baseline or adopted research idea rather than treating those roles as equivalent.

The [plan critique](plan-review.md) provides the reference-use matrix, priority order, feasibility assumptions and risk/acceptance mapping. None of these additions has yet been executed.

## Checks to maintain throughout

- **Data:** immutable raw outputs, stable source IDs, complete provenance where available, visible missing fields, and auditable transformations.
- **Correctness:** reference agreement for exact execution, explicit output units/aggregation, valid early stopping, and safe handling of unknowns/conflicts.
- **Quality:** held-out labels, separate semantic/extraction errors, and no silent manual corrections in automatic results.
- **Cost:** instrumentation from the first executor, calibration separate from evaluation, correct cache/build accounting, and no hypothetical timings reported as measurements.
- **Scope:** one-machine implementation first; approximately 100 real papers and 50K mock observations remain the final targets. Training models, distributed execution and arbitrary diagram reconstruction are deferred.

## Immediate next milestone

M1/M2 and the numerical/hybrid/vector/reuse/analytical implementations and studies are executed. The 60 source-QA questions are frozen, and geometric source recovery and the simpler dashboard are live. Contextual configuration-to-text links and their frozen predicate policy are published. Next finish source reference annotations and held-out answers, then the end-to-end baselines. Preserve completed v1 evaluation evidence; estimation improvements need fresh confirmation. Finish the method applicability matrix, clean rebuild orchestration and the final report using [the wrap-up checklist](../final-delivery-checklist.md). Optional user review does not block these stages. See [implementation status](../implementation-status.md), [analytical results](../results/analytical-evaluation-v1.md), [reuse results](../results/reuse-evaluation-v1.md), [vector results](../results/vector-evaluation-v1.md) and the [route audit](../results/routing-audit-v1.md).

## Documentation checked for this plan

- [Docling advanced options](https://github.com/docling-project/docling/blob/main/docs/usage/advanced_options.md) and [model catalogue](https://github.com/docling-project/docling/blob/main/docs/usage/model_catalog.md): table configurations and their quality/speed tradeoffs. Pin a tested configuration; merged cells can require special handling.
- [Docling enrichments](https://github.com/docling-project/docling/blob/main/docs/usage/enrichments.md): picture generation/classification/description capabilities. These support a staged figure pipeline; classification/descriptions are not chart digitization accuracy guarantees.
- [PyMuPDF rendering/coordinate guidance](https://pymupdf.readthedocs.io/en/latest/recipes-images.html): source-region rendering and coordinate handling.
- [ASU LLM API](https://docs.rc.asu.edu/ai/api): provider interface. The existing [research notes](research-notes.md) document the catalog inspection and its limitations.
- [ChartQA data](https://github.com/vis-nlp/ChartQA), [DePlot model card](https://huggingface.co/google/deplot), and [AxCell implementation](https://github.com/paperswithcode/axcell): checked for dataset inputs, chart-to-table baseline availability and runtime differences during the plan critique.

The [master design](master-plan.md), [physical methods/cost specification](../pilot/query-methods-and-costs.md) and [source fixture report](../pilot/first-step-results.md) provide the detailed existing contracts. This roadmap is the authoritative milestone sequence going forward.
