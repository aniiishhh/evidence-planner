# CSE 510: completeness-aware research evidence query engine

> **Historical design record.** This file preserves planning decisions and earlier checkpoint statements. For current behavior, results and remaining work, start with [the handoff](../AGENT_HANDOFF.md) and [implementation status](../implementation-status.md). Do not treat old “next step” text as a new instruction.

Planning draft, October 14, 2026. One implementer, no assumed deadline. Target: about 100 real papers and 50,000 synthetic result observations. The [first-step results](../pilot/first-step-results.md) now include a bounded source fixture and independent SQL references. Implementation is now active; the RocksDB/FAISS engine and development experiments execute. See [implementation status](../implementation-status.md) for measured progress and remaining work.

The expanded [query-method and cost specification](../pilot/query-methods-and-costs.md) defines twelve candidate plan families, including covering indexes, HNSW, IVFFlat, materialized aggregates and query-result caches, plus join alternatives. It supersedes narrower initial method lists below. All relevant options from the Q&A will receive applicability checks and staged experiments; none is presumed to win.

The [implementation roadmap](implementation-roadmap.md) is the authoritative milestone sequence. It adds explicit Docling/PyMuPDF ingestion, chart/diagram handling, deliverables, dependencies and exit checks to this design.

The [plan review](plan-review.md) records the critique and fixes. ChartQA evaluation and a bounded DePlot extraction comparison are explicit M3 work; AxCell supplies documented result/cell-role ideas with full reproduction conditional, ACORN informs filtered-search experiments, and RAG is an implemented comparison baseline. The user has agreed to independently review a sample of evidence/answers. Reporting groups must be separated from verified experimental comparison scopes before production aggregation or caching.

## 1. The project in plain English

Build a research evidence explorer that understands the difference between these questions:

| Question | Required operation |
| --- | --- |
| Find five relevant results about tool planning after 2023. | Filter metadata and rank by semantic relevance. |
| Which five methods have the highest success rate under evaluation setting X? | Select comparable measurements and rank their numerical values. |
| Which five best-performing methods under setting X use multi-step tool planning? | Check a semantic condition on the method configuration, connect it to measurements, then rank scores. |

The third question is the most interesting extension. It joins meaning from method descriptions with facts from result tables. Its answer must not quietly exclude a high-scoring method because a vector search failed to retrieve it.

Our engine will construct valid execution alternatives, estimate their costs, run one, and show the result, evidence, coverage, and plan. A user can compare the chosen plan with alternatives through an `EXPLAIN ANALYZE` view.

The class contribution is implementing and evaluating that engine: access paths, indexes, joins, typed operators, plan properties, statistics, and cost estimation. Extraction and language models supply data and interpretation; code controls execution and arithmetic.

```mermaid
flowchart LR
  A[100 research PDFs] --> B[Extract and validate evidence]
  B --> C[RocksDB records and indexes]
  B --> D[FAISS semantic indexes]
  Q[Question or structured query] --> V[Validate meaning and required guarantees]
  V --> P[Cost-based planner]
  C --> P
  D --> P
  P --> E[Execute typed operators]
  E --> R[Answer, citations, coverage and plan]
```

## 2. What changes from the proposal

1. Keep its completeness-aware focus, RocksDB, FAISS, real corpus, and controlled scalability experiments.
2. Replace the four-week/two-person allocation with the M0–M9 milestone sequence for one implementer, with M0's planning fixture complete.
3. Use roughly 100 papers overall, organized into a few benchmark families. Preserve broad discovery, but compare numerical scores only within explicitly compatible groups.
4. Add selected method and experimental-description chunks. Table rows alone often do not explain whether a method uses a particular capability.
5. Add indexed numerical access and an explicit distinction between semantic top-k and numerical top-k.
6. Define coverage through a valid execution argument. A complete ordered index can establish a maximum without reading every result. Revise statements that all maxima require visiting every eligible record.
7. Make mock data a relationally connected workload generator, with realistic vectors and controlled difficulty, rather than cloned rows or arbitrary random embeddings.
8. Keep charts bounded: simple bar/line charts, uncertain values marked, no promise of accurate arbitrary figure digitization.

## 3. A schema that represents actual evidence

Use logical entities with explicit IDs and relations. RocksDB stores encoded records and application-maintained indexes; these are not automatically managed SQL tables.

| Entity | Important fields and relationships |
| --- | --- |
| Paper | arXiv ID and version, title, year, URL, PDF hash, ingestion version and status. |
| Method configuration | Method identity, configuration ID, base model, tool access, prompt/setup variant, supported capability claims and their evidence IDs. |
| Benchmark | Canonical name, aliases, version, task/subset definitions. Distinguish related benchmark variants. |
| Evaluation context | Benchmark version, split, task subset, metric definition, aggregation level, protocol, budget/attempt limits, evaluator version, applicable experimental controls. |
| Observation | Method configuration ID, evaluation context ID, metric ID, raw printed value, normalized numeric value/unit, reported precision, optional run/seed, uncertainty, validation status, evidence IDs. |
| Evidence item | Paper version, page, table/figure label, row/column or series coordinates, bounding box, raw text, crop path and hash, extraction model/prompt/version, review status. |
| Text chunk | Paper/section, text, source coordinates, explicit method/configuration links when supported. A paper-level claim is not automatically true of every method in its tables. |
| Chart series | Evidence ID, series label, axis names/units/scales, ordered points, approximate-value flags or intervals. |
| Embedding reference | Model/version, input-template hash, dimension, normalization, embedding ID, vector position, target entity and index generation. |
| Ingestion manifest | Pages/evidence detected, attempted, extracted, rejected and audited; failures and reasons. Unknown extraction coverage remains unknown. |

One observation is one reported measurement, not an entire multi-metric table row. A row can create several observations linked to the same source evidence. Repeated claims across papers retain provenance but need a canonical-result/deduplication policy.

Compatibility is operator-specific. Declare which dimensions must match, which may vary, and which are unknown. Two unknown settings do not establish compatibility. A question about the best agent may intentionally vary base model, but must say so; a controlled comparison may hold it fixed.

Numerical top-k must specify its result unit: observations, configurations, or distinct methods. For distinct methods, choose an explicit policy for multiple runs/configurations. Never silently turn repeated citations or multiple seeds into extra independent results. Differences in percentage scores should distinguish percentage points from relative percent change. Average queries need a declared population and weighting policy.

## 4. Why these storage components earn their place

**RocksDB:** durable records, metadata postings, relation lookups, ordered score keys, statistics, and cached extraction/model outputs. Implement indexes rather than expecting a built-in query optimizer. Start with prefixed keys; use column families only when the selected Python binding supports the required semantics cleanly.

Conceptual keys:

```text
paper/<paper-version>                         -> paper metadata
observation/<observation-id>                  -> measurement and relationships
evidence/<evidence-id>                        -> provenance and extraction status
posting/benchmark/<benchmark-id>/<obs-id>      -> compact membership
link/config-observation/<config-id>/<obs-id>  -> relation lookup
score/<comparison-group>/<sort-value>/<id>    -> covering payload where useful
embedding/<index-generation>/<position>       -> entity mapping
stats/<generation>/<statistic>               -> counts, histograms, samples
```

Encode numbers in order-preserving binary form; ordinary decimal strings do not sort numerically. Record/index updates within RocksDB use atomic batches. Keep a single writer initially. [RocksDB operations](https://github.com/facebook/rocksdb/wiki/Basic-Operations).

**FAISS:** semantic discovery over contextual descriptions of observations and selected method text. Separate entity types with selectors or dedicated indexes as appropriate. Start with normalized text embeddings and an exact reference index. Never mix embedding-model spaces or use similarity as a numerical score.

**Files:** content-addressed PDFs, crops, and cached vectors on disk; RocksDB holds paths/hashes. This avoids adding large image values to the main record workload.

**SQL baseline:** use SQLite initially as an independent reference for structured queries and joins; consider DuckDB for result analysis if needed. This lets us honestly test where ordinary SQL already works well. No additional production database is justified yet.

Build immutable corpus/index generations for the initial project. A manifest links RocksDB data, vector mappings, embedding settings and FAISS index files. Publish only a fully verified generation; startup rejects mismatches. RocksDB batches do not make an external FAISS file transactionally consistent. Retain vectors so indexes can be rebuilt. Verify wrapper support for snapshots and batch operations during the pilot.

## 5. The planner

### A small, explicit query representation

Start with a typed JSON query interface. Add natural language as a translator into the same representation, validated against an allowed schema. Ambiguous benchmark, ranking, or comparison settings require clarification or separate result groups.

Represent filters, required relations, ranking expression, aggregation, k, comparison policy, and exact/approximate mode. Track each plan's output properties: sort order, coverage, predicate evaluation status, and approximation. The planner can reorder operations only when their meaning is preserved.

### Physical alternatives

| Plan | Suitable workload | Validity requirement |
| --- | --- | --- |
| Full scan plus computation | Reference and sometimes broad queries | All eligible stored records processed with the same semantics. |
| Posting intersections plus indexed fetch | Exact numerical filters/aggregations | Postings complete for the selected corpus generation; residual conditions checked. |
| Ordered score scan | Numerical top-k/min/max | Index order matches ranking and comparison scope; residual predicates, duplicates and ties handled before stopping. |
| Filter first, exact semantic ranking | Filtered relevance queries | Exact scores over the complete eligible ID set. |
| Exact global vector search, then filter | Filtered relevance baseline | Exact global prefix contains enough eligible results; expand when needed, with a defined tie policy. |
| Metadata filtering, then semantic verification, then numerical ranking | Hybrid question | Semantic predicate evaluated on all needed candidates/configurations. |
| Ordered score scan, then semantic verification | Hybrid numerical top-k | Visit in score order until enough qualifying distinct results establish the answer; unresolved better candidates prevent an exact claim. |
| ANN candidates, then filter/verify | Explicit approximate discovery | Report approximate retrieval and compare recall against the exact reference. |

For hybrid queries, implement method-to-observation joins/semijoins and cache semantic decisions by configuration, supporting evidence, predicate, model and prompt version. This avoids classifying the same method repeatedly for every metric row.

The ordered hybrid path is a valuable extension: it may verify only the highest-scoring configurations instead of classifying the entire group. Its stopping argument applies to a fixed, consistent predicate evaluation policy. It does not prove that the language model correctly understands the capability. Human labels separately measure that error.

FAISS can prioritize likely matches for a preview. Strict mode must still account for omitted candidates that could change the numerical answer. Finding k results with ANN is not an exact stopping certificate.

### The FAISS experiment needs an early feasibility check

Flat vector-first search examines the whole vector collection; requesting a small k does not avoid that work. Repeated expansions can repeat it. Flat subset search has a specially optimized `IDSelectorArray` path. This makes filter-first a strong candidate, so we must measure real crossover behavior rather than promise a balanced contest. Wrapper/selector compatibility must be verified in our pinned build. [FAISS index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes), [per-query search parameters](https://github.com/facebookresearch/faiss/wiki/Setting-search-parameters-for-one-query).

Keep both exact plans as honest baselines. Add one approximate alternative, preferably HNSW, only behind an explicit discovery mode and after exact correctness works. Tune its latency/recall tradeoff; a measured recall target is not a per-query guarantee. The numerical and hybrid operator choices provide useful optimization questions even if one Flat plan dominates.

### Cost estimation and limited adaptation

Use a calibrated model before considering a learned optimizer:

```text
estimated time = setup + posting/intersection work + sequential scan work
               + batched/random record fetch work + vector work + join work
               + sorting/top-k work + uncached semantic verification work
```

Collect counts by benchmark/context/entity type, selected joint counts, score distributions, vector dimension, and cache state. Estimate filter intersections from postings when cheap. Include statistics gathering and planning in reported time.

Fit operation costs using local microbenchmarks, with distinct batch and cache conditions. Do not assume one constant cost for every read or dot product. Estimates such as candidate count approximately k/selectivity are only starting assumptions: correlation with vector rank or score order can break them. Record observed candidate survival by rank bucket; use conservative fallback estimates when evidence is weak.

After a batch, compare observed survival and remaining work with the prediction. Permit one switch to a cheaper valid path, retaining evaluated candidates and consistent predicate outputs. Measure switching overhead; disable adaptation if it adds no benefit.

The planner minimizes estimated cost only among plans allowed by the query's guarantees. It must be allowed to choose RocksDB-only execution.

## 6. Coverage that can be explained and tested

Return an answer record with corpus generation, comparison scope, plan, source citations, candidate/eligible/evaluated counts where known, rejected/unknown settings, approximation status, and one coverage reason:

- Complete enumeration of eligible stored evidence.
- Result established by a complete ordered index and a valid stopping condition.
- Result limited to a retrieved candidate set.
- Unresolved because evidence, settings, or semantic decisions are missing.

Also report extraction/audit status separately. Never invent a total number of missing PDF facts. Automated detection counts measure processing coverage, not true extraction recall; manually annotated pages provide a bounded recall evaluation.

Model confidence, embedding similarity, and exact database execution are different quantities. Confidence scores cannot certify semantic truth. Approximate chart intervals that overlap should not support a definite winning method without qualification.

## 7. Real papers and useful synthetic data

### Real corpus: about 100 papers

Start with five papers, then 20, then about 100. Use benchmark anchor papers and arXiv searches/citation trails to find related agent evaluations. Candidate families include WebArena, ToolBench/StableToolBench, and SWE-bench; select the final families after checking repeated comparable results and extraction quality. Keep versions and subsets distinct. These are discovery seeds, not a verified 100-paper manifest yet.

Freeze paper IDs/versions, dates, inclusion rules, and hashes. Include difficult or failed extractions in the manifest. Preserve results tables, captions/footnotes, and linked method/setup passages. Do not rerun the underlying agent benchmarks; query their published evidence. [WebArena paper](https://arxiv.org/abs/2307.13854), [ToolBench repository](https://github.com/OpenBMB/ToolBench), [SWE-bench Verified](https://www.swebench.com/verified.html).

### Synthetic corpus: 50,000 observations plus related entities

Generate a hierarchy: papers -> method configurations -> evaluation contexts -> observations -> source evidence and text. Fifty thousand refers to measurement observations, not all keys or all entities. Produce nested 1K/10K/25K/50K subsets with valid references and stable seeds.

Learn reasonable distributions from the real pilot: observations per table/paper, configurations per method, benchmark frequency, missing fields, repeated reported results and score precision. Generate compatible combinations conditionally, rather than choosing columns independently. Explicit stress variants may deliberately break compatibility and must be labeled.

For semantic search, create fictional method descriptions from real-style templates with known capabilities, then embed a bounded set of distinct descriptions. Reuse cached vectors only where inputs are identical; create distinct contexts or controlled normalized vector perturbations for scaling. Label perturbation-based experiments as simulations, and use a held-out genuinely embedded text subset to check that conclusions survive realistic geometry. Do not pretend perturbed vectors were returned by an embedding model.

Maintain two views: a realistic synthetic corpus preserving relationships, and controlled stress variants where selectivity/correlation is deliberately manipulated. Stress labels need not represent natural text meaning; document that distinction and do not use them to score semantic understanding.

Vary metadata selectivity, skew, positive/neutral/negative correlation between filters and vector rank, and correlation between semantic membership and numerical score. Also vary fan-out, duplicates, missing settings, ties, and data locality. Audit the achieved distributions, not just generator parameters.

Export expected eligible sets, sorted numerical answers and semantic predicate labels, plus generation parameters. Synthetic citations use a separate namespace and never point to real PDFs. Keep real and synthetic search/demo modes separate. This dataset tests execution and scaling; it cannot establish extraction accuracy.

At the catalog's 2,560 dimensions, 50K float32 vectors alone use about 512 MB (488 MiB); 4,096 dimensions use about 819 MB (781 MiB). Extra indexes/copies increase this. Begin on one CPU machine, record RAM and threads, and use HPC for larger runs only if local measurements require it. Model API access and Slurm compute access are separate capabilities.

## 8. How we will get defensible results

**Execution correctness:** compare every exact physical plan with a simple full-scan reference on the same frozen data, query semantics and semantic labels. Add an independent SQL check for structured cases. Include zero matches, k larger than the population, ties, missing settings, duplicated results, mixed units, direction changes, stale IDs and mismatched generations.

**Extraction and answer quality:** keep the proposal's 60 questions as an initial test set, with 20 development and 40 held out. Split papers before prompt/model tuning; deduplicate repeated source claims across the split where feasible. Include semantic retrieval, numerical ranking, hybrid queries, chart questions and deliberate abstentions. Document the final distribution; 40 test questions support descriptive findings, not broad claims of superiority.

Manually check at least the proposed 20 tables and 10 simple charts, plus method-evidence links. Annotate complete selected source regions, including missed entries. Report raw extraction quality and results after manual corrections separately. Evaluate end to end against human PDF evidence, and execution separately against stored records. A full scan of bad extraction is not a gold answer.

**Baselines:** text-only RAG with the same corpus/models; structured top-k without coverage checks; fixed valid physical plans; a selectivity-rule planner; and our cost-based planner. Compare SQL on the structured workload. Use exact filtered vector search as the ANN reference. Removing coverage checks is an ablation, not evidence that every speed difference comes from the planner.

**Metrics:** numerical correctness, citation support, semantic predicate accuracy, retrieval/ANN recall, correct and excessive abstention, extraction precision/recall on audited material, p50/p95 execution and total latency, planning overhead, join/record access counts, vector work where measurable, semantic calls/cache hits, memory and index-build cost.

Measure planner regret as selected-plan time divided by the fastest measured valid candidate for that query. Report distributions and worst cases, plus comparison to the best fixed strategy across the workload. The hindsight fastest-plan oracle is an evaluation aid, not available to the planner.

Randomize execution order, distinguish warm/cold conditions, repeat enough runs for stable timing, and record hardware/thread/library settings. Separate API latency, parsing, embedding, planning and local execution. Count logical record accesses separately from physical storage I/O; do not label a Python `get` count as disk reads. Do not train the cost model on held-out workloads.

A successful result has zero known exact-plan disagreement with its reference on the released workload, honest coverage labels, measured quality/error cases, and evidence showing where optimization helps. Speedup is a hypothesis, not a promised outcome. If one strategy wins consistently, report it and simplify the planner.

## 9. Milestones for one implementer

Detailed work packages, deliverables, dependencies and acceptance checks are in the [implementation roadmap](implementation-roadmap.md).

| Milestone | Deliverable | Status |
| --- | --- | --- |
| M0 | Five-paper source fixture, schema draft and independent query references | Complete, with annotation limitations |
| M1 | Reproducible environment, model endpoint checks and data/query contracts | Implemented and checked |
| M2 | Automated Docling table/text extraction with PyMuPDF source crops | 100 papers processed; source-quality coverage incomplete |
| M3 | Bounded chart extraction, diagram descriptions and extraction-quality report | Bounded development runs complete; broader source evaluation pending |
| M4 | RocksDB storage/indexes, exact numerical execution and instrumentation | Implemented; numerical/hybrid frozen evaluation complete |
| M5 | Exact FAISS retrieval, semantic/hybrid joins and five-paper demonstration | Implemented; contextual source links need expansion |
| M6 | About 100 real papers, 50K connected mock observations and frozen workloads | Corpora and engine workloads complete; source-QA set pending |
| M7 | HNSW, IVFFlat, covering/join variants, materialized aggregates and caches | Implemented; numerical reuse/roll-up/maintenance study complete; final applicability matrix pending |
| M8 | Calibrated cost model, valid-plan selection, overhead/regret evaluation | Numerical/hybrid/vector/reuse studies complete; misses and route audits retained |
| M9 | Held-out evaluation, evidence explorer, reproducible report and demo | Dashboard and engine reports verified; source QA/end-to-end/final delivery pending |

Build ingestion and synthetic generation as resumable, cached stages. Begin instrumentation with the first executor. Tables can support storage/query development while difficult chart cases are investigated. Defer distributed execution, model training, arbitrary semantic joins, arbitrary diagram reconstruction and broad chart support. HNSW and IVFFlat remain bounded planned comparisons under the expanded scope.

## 10. Model policy and next action

Start with `qwen3-embedding-4b`; compare the 8B embedding model only on development retrieval labels before freezing a vector space. Pilot `qwen3-vl-32b` and `gemma4-31b-it` for chart/table repair; pilot a schema-capable language model such as `qwen36-35b-a3b` for query translation. These are catalog-based candidates, not quality-tested winners.

Voyager exposes a typed Verdicts API that may help semantic predicate evaluation. Its probability/confidence outputs require evaluation on human labels and cannot establish completeness. There was no dedicated reranker listed in the inspected API snapshot; model-based reranking is optional and belongs only in a query whose ranking semantics specify it.

Implementation now has measured numerical/hybrid, authored-text vector and numerical reuse cost models, verified exact execution and a natural-language visual dashboard. See [implementation status](../implementation-status.md) for current evidence and limitations; the original [first-step results](../pilot/first-step-results.md) remain a separate planning fixture. Next: frozen source-QA questions, broader chart/diagram and method-link quality, remaining query operators and end-to-end/applicability/rebuild/report work. Estimation improvements must preserve v1 results and use fresh confirmation. The [research notes](research-notes.md) and [cost specification](../pilot/query-methods-and-costs.md) retain the design rationale.
