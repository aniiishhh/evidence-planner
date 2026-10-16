# Query methods and cost estimation

October 14, 2026. Design specification. No RocksDB/FAISS performance measurements or calibrated cost coefficients exist yet.

## Scope and evidence

The background ChatGPT Q&A, pages 18–23, proposes filter-first, vector-first, full scan, indexed aggregation, ordered numerical indexes, HNSW, and cached/precomputed aggregates. Keep all seven relevant ideas. The earlier four-week recommendation to defer caches is not binding: the user has requested broader experiments and no deadline is assumed.

The seven ideas become twelve concrete physical plan families below. Indexed aggregation is split into record-fetch versus covering access; cached query results and precomputed group aggregates are separate because they answer different workloads. Two hybrid semantic/numerical orders address the project's central question. These are alternatives for appropriate query classes, not twelve interchangeable ways to answer every question.

## Candidate catalogue

| ID | Access/execution method | Queries | Main cost drivers | Correctness/eligibility |
| --- | --- | --- | --- | --- |
| P01 | Full scan, residual filtering, computation | All exact reference classes | Bytes decoded, predicates, optional vectors, join and top-k work | Complete frozen generation; reference semantics match the query. |
| P02 | Metadata postings/intersection, batched record fetch, aggregate or rank | Numeric and metadata | Posting lengths, intersections, selected records, fetch batches | All eligible IDs represented; residual conditions checked. |
| P03 | Composite ordered numerical index with residual checks | Numeric top-k, MAX/MIN, ranges | Seek, entries visited, distinctness and tie checks | Ordered value encoding and group scope are correct; safe stopping established. |
| P04 | Covering secondary index | Numeric lookup/aggregation | Index bytes/entries scanned; little/no base-record fetch | Index contains all required values and filter fields; provenance fetched if not covered. |
| P05 | Filter first, exact FAISS subset ranking | Filtered semantic top-k | Posting intersection, selector construction, selected vector work | Exact ranking over the complete filtered subset. |
| P06 | Exact global vector prefix, metadata filtering and expansion | Filtered semantic top-k | Full vector pass per search, heap work, distinct candidate fetches, expansions | Exact global prefix yields k eligible hits or exhaustion; tie policy honored. |
| P07 | HNSW candidates, post-filter and expand | Approximate semantic discovery | Actual graph visits/distances, efSearch, expansions, metadata | Explicit approximate mode. Enough hits does not certify exactness. |
| P08 | IVFFlat with eligible-ID selector and nprobe sweep | Approximate filtered semantic discovery | Centroid search, selected list lengths, selector tests, distance work | Partial probes approximate. Only a verified exhaustive configuration can enter exact mode. |
| P09 | Metadata selection, method/configuration semijoin and semantic verification, numerical ranking | Semantic condition plus best score | Join fan-out, distinct configurations, uncached predicate decisions, top-k | Evaluate all relevant configurations or otherwise establish omitted candidates cannot win. |
| P10 | Numerical order first, method/configuration verification, safe early stopping | Semantic condition plus numerical top-k | Ordered entries until k qualifying distinct results, predicate calls | Fixed predicate policy and complete score order; unresolved higher candidates block exact output. |
| P11 | Versioned precomputed count/sum/min/max or group ranking | Repeated exact group queries | Lookup, compatible roll-up, provenance reconstruction | Query filters/group/dedup policy exactly covered. AVG uses sum/count with correct weighting. |
| P12 | Versioned full query-result cache | Identical repeated queries | Cache lookup, payload load and miss fallback | Key includes canonical query, corpus/index generation, comparator, semantic model/prompt policy and mode. |

P02 and P04 test whether avoiding base-record reads pays for larger index payloads. P11 is reusable across compatible queries; P12 requires the same query semantics. Neither is simply a faster cold scan.

### Join alternatives within P09/P10

- **J1, index nested loop:** selected configuration IDs probe `configuration -> observation IDs`. Useful when few configurations qualify.
- **J2, hash semijoin:** hash the qualifying configuration IDs and scan an observation stream. Useful when eligible observations are already being scanned or many configurations qualify.
- **J3, posting/bitmap semijoin:** intersect configuration-derived observation IDs with metadata postings. Useful when ID sets are compact and reused.

Classify a configuration once per predicate/evidence/model policy and reuse that decision for its measurements. Deduplicate before multiplying semantic work through join fan-out. Use J1/J2 as the initial implementation choices; add J3 when measurements justify its additional representation. No semantic all-pairs join is needed.

### Legality before cost

An observation's source reporting group is not automatically a verified comparison scope. Preserve baseline origin, task-set/evaluator identity, aggregation and required controls before selecting P03/P04 or building P11/P12. Source-local descriptive queries must remain explicitly scoped; unknown controls and duplicate source claims cannot silently become one pooled experiment. See the [plan review](../design/plan-review.md).

Pure numerical maximum/average/count queries cannot use semantic top-k as a candidate restriction. P07/P08 do not enter an exact query merely because their measured recall is high. P10 cannot answer an unrestricted AVG by stopping after k matches. P11/P12 are ineligible when stale or when residual filters are not covered.

For strict semantic predicates, exactness means execution relative to a specified, frozen evaluation policy/labels. It does not establish that the model's interpretation is true. Unknown labels remain unknown. A smaller model is not an equivalent physical implementation unless its quality contract is explicitly defined and evaluated.

Different relevance definitions must remain different operators: cosine ranking, lexical ranking, reranker ranking and numerical ranking are not interchangeable plan choices. BM25/reranking can be later product experiments but should not be mixed into the initial same-answer planner competition.

### Build and experiment order

1. P01–P06, J1/J2: exact reference and access paths.
2. P09/P10: method evidence join and semantic/numerical operator ordering.
3. P07/P08: both HNSW and IVFFlat in a bounded approximate-mode bake-off, rather than selecting one from intuition.
4. P11/P12: repeated-workload experiments including build/update/storage costs and invalidation tests.
5. One adaptive switch, after the cost model works, only between paths preserving the same output contract. Retain visited IDs/decisions and include sunk work and switch overhead.

This sequence retains every relevant option while keeping each stage testable. Remove an option only with a recorded result, an implementation limitation, or clear lack of applicability.

## Cost model: estimate work, then price the work locally

### Statistics

Record generation-specific entity counts, record/value byte sizes, metadata frequencies and selected joint frequencies, posting sizes, evaluation-context populations, configuration-to-observation fan-out, score histograms, distinct configuration counts, and index parameters. Preserve known/unknown distinctions.

Use exact posting intersections for cardinalities when cheap, charging that work to planning. Otherwise use sampled/joint estimates; multiplying independent selectivities is a fallback assumption, not a fact. Maintain query-conditioned survival rates by semantic rank bucket and numeric score bucket. Keep cache-hit statistics specific to the cache and workload.

For ANN, record list occupancies, visited vectors and recall measurements. HNSW work cannot be reliably derived from N alone. IVFFlat's `nprobe/nlist * N` is only a rough prior; use real list sizes and measured scanning/filter costs.

### Empirical operation models

Define functions, calibrated on the actual backend, binding and machine:

```text
S(N, bytes, cache_state)         sequential scan + decoding + residual predicate work
I(posting_lengths, format)      posting intersection/union work
F(ids, bytes, batch, locality)  record retrieval and decoding
V(n, dimension, k, batch)       exact vector distance + selection work
H(graph_params, query_stats)   HNSW traversal + candidate selection
L(centroids, lists, selector)  IVF coarse search + selected-list processing
J(left_count, fanout, method)  join/semijoin work
K(m, k, order)                 sorting or bounded top-k work
A(configs, policy, cache)      semantic predicate latency and token usage
```

Setup, mapping, selector construction, serialization and final evidence hydration are explicit terms. Define what each function includes to avoid charging vector top-k twice or counting a predicate-cache lookup as both a full inference and a hit. Initially use a single-threaded synchronous executor model. Parallel execution later requires critical-path/batch models rather than summing all operator wall times.

Fit small interpretable nonnegative regressions or piecewise empirical lookup curves. Batch size, dimension, cache state and locality matter; a universal `one read = x ms` coefficient is insufficient. Use measured percentile/residual ranges as well as a point estimate. Missing calibration returns `estimate unavailable` with a conservative valid fallback, not invented timing numbers.

### Plan estimates

Let N be all observations/vectors for the relevant stream, M the metadata-eligible count, C the number of distinct configurations needing verification, R the examined prefix, B the batch size, k the requested result count, and a the number of repeated exact Flat searches.

| Plan | Main estimate, plus shared final evidence hydration |
| --- | --- |
| P01 | `S(N, bytes, state) + required J + K(M,k) + V(M,d,k)` only if relevance ranking is requested. |
| P02 | `I + F(M,B,locality) + J + K(M,k)` or linear aggregation. |
| P03 | `seek + R * index_entry_cost + residual checks + F(uncovered IDs)`; R includes rejected/duplicate/tied entries. |
| P04 | `seek/intersection + covered index scan + aggregation/top-k`; no base-record read only when all needed fields are covered. |
| P05 | `I + selector/map setup + V(M,d,k)`. |
| P06 | `sum over expansions V(N,d,k_i) + F(distinct candidate IDs) + candidate filters`; repeated search work is not erased. |
| P07 | `sum H(efSearch_i,statistics) + candidate filter/fetch work`; duplicates cached but graph work can repeat. |
| P08 | `L(nlist,nprobe,list sizes,selector) + candidate selection/fetch`; charge selector checks and all actually visited entries. |
| P09 | `I + J + A(C,policy,cache) + numerical aggregation/ranking`. |
| P10 | `ordered-prefix access(R) + J + A(distinct configurations in R,policy,cache)`. |
| P11 | `aggregate lookup + supported roll-up + payload/provenance assembly`. |
| P12 | `cache lookup + hit payload` on hit, otherwise `cache lookup + selected fallback + cache population`. |

An initial estimate `R approximately k/p` is permitted only as an independence prior. Prefer cumulative bucket estimates: find the smallest prefix whose estimated qualifying distinct configurations reach k, accounting for fan-out and duplicates. Neither estimate is a stopping proof. Runtime decisions use actual observations and the plan's validity conditions.

For LLM verification, track input/output tokens, request overhead, throughput, batching, retries, queue latency and cold/hot decision caches separately. Measure model latency on actual requests before fitting A. Voyager's indicative price metadata is not a user's billed-dollar cost; optimize wall time/requests/tokens under the chosen quality contract.

### Index and cache maintenance belong in the comparison

Report build time, bytes stored, memory, rebuild/invalidation work and update amplification. For a workload W with Q queries between rebuilds, evaluate `(build + maintenance + sum query times)/Q` alongside query-only latency. A cached answer does not win the cold-query benchmark by having its construction omitted.

For expected cache cost, estimate `lookup + h*hit_load + (1-h)*(fallback + populate)` from a separately specified repeated-query workload. Runtime performs the lookup; do not assume advance knowledge of a hit. A grouping summary must include the exact comparator, filter scope, provenance and dedup policy. Unknown coverage counts cannot be filled in with arbitrary numbers.

## Calibration and validation experiment

1. Freeze backend/library versions, corpus generation, threads and machine settings. Keep embeddings cached, with API time outside local access-path calibration.
2. Run operator sweeps on 1K/10K/25K/50K synthetic observations with realistic dimensions and payload distributions. Vary batch sizes, k, selectivity (including 0 and 100%), cache regimes, fan-out and data locality. Measure set-up costs as well as throughput.
3. Use clustered real-style vectors and genuinely embedded held-out texts. Include independent and correlated metadata/rank cases. Random noise alone is not a realistic semantic workload.
4. Split calibration and evaluation by query templates and generator seeds; hold out stress regimes where possible. Fit on calibration only. Expensive costing samples count toward planning time.
5. Execute all valid candidate plans for each evaluation query to obtain a hindsight fastest-plan reference. Check exact results before comparing times; evaluate ANN recall against exact search. A measured recall target such as 0.95 is a development acceptance threshold, not a certificate for each query.
6. Randomize plan order and use controlled warm-up/repetitions. Estimate p50/p95 and variability; if a difference is below timing noise, treat plans as practically tied. Distinguish warmed caches, reopened processes and genuinely cold storage. Do not call a reopened process a cold-disk test without verification.
7. Report latency prediction error, cardinality error, planning overhead and regret `T(chosen)/min T(valid candidates)`. Near-zero true cardinalities need absolute-error reporting; avoid undefined ratio metrics. Report median, tail and worst-case regret, plus the best fixed strategy and a simple selectivity-rule baseline.
8. Test P11/P12 in their own workload with repeated queries, misses, changed corpus generation, changed semantic policy and incompatible residual filters. Measure query-only and amortized costs.

The default planning objective is wall time subject to the query's correctness/quality contract and a stated memory budget. Report tokens/request work separately rather than summing unrelated units with arbitrary weights. Keep source-QA accuracy questions separate from larger seeded execution/cost workloads. A 50K-observation benchmark may be memory-resident; report its measured CPU/memory/I/O behavior and do not imply disk-scale performance. If one exact strategy dominates a regime, accept that outcome and simplify its plan choice.

Count logical lookups separately from physical I/O. FAISS distance counters may be backend/index-specific; use verified counters where available and label calculated work estimates as estimates. Include metadata fetch, ID translation and duplicate handling in query time. If adaptation is enabled, cost its remaining work plus overhead; sunk work still appears in actual total time.

## Sources and status

- Background: `/Users/anishk/Downloads/Explain CSE 510 Proposal.pdf`, pages 18–23. Its sample timing figures remain hypothetical.
- [FAISS index types](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes), [per-query selectors](https://github.com/facebookresearch/faiss/wiki/Setting-search-parameters-for-one-query), [FAQ](https://github.com/facebookresearch/faiss/wiki/FAQ): checked through current official docs/Context7. Flat, HNSW and IVF have different work/accuracy behavior; test the pinned implementation.
- [RocksDB operations](https://github.com/facebook/rocksdb/wiki/Basic-Operations), [MultiGet performance](https://github.com/facebook/rocksdb/wiki/MultiGet-Performance): support distinct batch/locality estimates. Do not assume Linux async-I/O optimizations are available through the macOS Python binding.

Completed now: catalogue, legality conditions, feature definitions, formula structure, measurement protocol and first source-grounded query fixture. Still pending: physical plan implementations, coefficient fitting, crossover measurements and all performance conclusions.
