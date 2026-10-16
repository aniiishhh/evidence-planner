# Planner demonstration protocol

> **Historical design record.** This file preserves planning decisions and earlier checkpoint statements. For current behavior, results and remaining work, start with [the handoff](../AGENT_HANDOFF.md) and [implementation status](../implementation-status.md). Do not treat old “next step” text as a new instruction.

User direction, October 14, 2026: an observable, sophisticated planner is central to project success. Purposefully select papers and construct controlled mock workloads that exercise meaningful execution alternatives. Retain the agreed scope. Manual review is optional and must not block implementation or experiments.

## What the planner must demonstrate

1. Compile a query into typed operators and reject invalid execution alternatives.
2. Enumerate applicable access paths, join/semijoin methods and operator orders.
3. Estimate cardinalities and costs from data statistics and calibrated operation measurements rather than hard-coded scenario names.
4. Choose different plans when the same query template is run under materially different distributions/selectivities.
5. Show estimated versus actual rows, vector work, record access, predicate calls and time, including planning overhead.
6. Support a controlled adaptive-replanning example using observed candidate survival. Preserve previous work and semantics; measure switch overhead.

Simply displaying different plans for unrelated query types does not establish cost-based optimization. Include at least one same-semantics crossover within a query family, plus distinct numerical, semantic and hybrid examples. The final demonstration should explain why choices change.

## Three data tracks

| Track | Selection policy | Supported claim |
| --- | --- | --- |
| Real evidence | Purposefully curate approximately 100 papers with useful overlaps, varied layouts and different query needs; publish inclusion rules and comparison scopes | Real-source usefulness and extraction/answer behavior on this curated corpus |
| Controlled crossover workloads | Generate 50K connected mock observations with deliberately varied selectivity, rank correlation, fan-out, locality and repetition; label the scenarios and generation choices | Planner behavior and performance under specified conditions |
| Held-out robustness | Freeze additional parameter combinations, seeds and query instances after workload development; evaluate without retuning | Generalization within the declared workload family |

Selecting favorable demonstration cases is an intentional experimental-design choice. Keep this distinction visible in the report; these cases do not establish average performance over all possible research corpora. Preserve an evaluation result for every frozen scenario, including cases where the planner chooses poorly. No published paper values or measured timings are changed to make a plan win.

## Concrete crossover scenarios

| Scenario | Controlled variation | Alternatives | What it should reveal |
| --- | --- | --- | --- |
| Numerical top-k | A frequent versus rare residual metadata condition; matches concentrated near the high-score end versus far down the score order | P03 ordered scan versus P02 postings/fetch/top-k, with P04 covering variant | Small ordered prefixes versus avoiding a long rejected prefix |
| Semantic filtering | Eligible subset size, vector/metadata correlation, k and vector dimension | P05 exact subset versus P06 exact global prefix; P07/P08 only under an explicit approximate contract | Filter/index overhead, contiguous versus subset work, repeated expansion and recall/work tradeoffs |
| Hybrid best-performing methods | Semantic membership concentrated among high scores versus mostly low scores; configuration fan-out and metadata restriction | P09 filter/semijoin/verify/rank versus P10 score-order/verify; J1/J2 join variants | Verification order, batching, repeated configuration avoidance and safe early stopping |
| Aggregation | Narrow versus broad context filters; covered versus uncovered fields; one-shot versus repeated compatible group queries | P01 scan, P02 indexed fetch, P04 covering scan, P11 materialized summaries | Record/index access versus summary maintenance and reuse |
| Repeated queries | Declared hit/miss patterns and changed corpus/predicate generations | P12 cache plus normal fallback | Reuse and invalidation, with build/population costs visible |

Expected favorable regimes above are hypotheses to test. Prefer intrinsically different access patterns over repeatedly comparing algorithms whose work is almost identical. Not every plan needs a winning regime. If P05 dominates P06, retain the result and establish the planner demonstration through other nontrivial alternatives. Do not force an invalid approximate method into an exact comparison.

For cold semantic predicates, use genuine model execution and record batching/queueing. Cached replay tests local engine execution separately. An optional calibrated simulator can study model-cost sensitivity but must be labeled simulation; injected waits are not live model performance measurements.

## Early development sequence

- M1: make the typed query/plan-property contracts and specify this scenario matrix.
- M4: run a small controlled generator through actual RocksDB access paths, starting with numerical top-k crossovers. This can use M0 fixtures and generated data while Docling is being developed. Instrument and fit initial local cost estimates immediately.
- M5: add exact FAISS and hybrid join/order cases and a preliminary planner/explain view. Establish a measured plan switch before the 100-paper ingestion finishes.
- M6/M7: populate the full 50K hierarchy, add approximate/reuse alternatives, and freeze scenario definitions and held-out workload instances.
- M8/M9: refine cost estimation, demonstrate adaptive reoptimization, evaluate all frozen scenarios and complete the real-source explorer/report.

An experiment that finds no useful crossover triggers changes to data distributions, access-path design or the candidate space, followed by new development measurements. It is not grounds to quietly replace the central deliverable with a fixed strategy. After developing the scenarios, hold out fresh seeds/instances for the final evaluation.

## Demonstration and evaluation checks

- Same query template and output contract, different dataset conditions, at least two genuinely measured preferred plans.
- Planner selection uses accessible statistics and calibrated costs; it cannot see the hindsight fastest-plan answer or a scenario-to-winner lookup table.
- Exact paths agree with an independent execution reference on the frozen records/predicate policy. ANN quality is evaluated separately under its declared mode.
- Compare each fixed valid strategy, a simple selectivity-rule planner, the cost-based planner and a hindsight best-plan oracle. Use equal workload/scenario weighting declared before the final run.
- Show workload-total latency including planning and practical differences relative to timing variability. Aim to beat the best fixed strategy on the deliberately mixed demonstration workload; report the measured margin rather than promising an unmeasured speedup.
- Report per-scenario costs, regret, planning/switch overhead, memory, cache regime and build/maintenance costs. Include bad choices and meaningful failure cases.
- Real-corpus results remain separately identifiable from controlled mock-data demonstrations.

## Proceeding without manual review

Use generated-data expected answers, independent execution references, dataset-provided ChartQA labels, deterministic unit/value/compatibility checks, source citations and model disagreement/consistency checks to continue work. These support different claims: exact execution on a frozen dataset does not establish perfect extraction from its source PDFs.

Unresolved records remain flagged, excluded from strict comparisons where necessary, or presented as source-local claims. Model-reviewed evidence remains labeled as such. Human source accuracy is not assumed.

If a human check is useful, prepare three to five items at a time, each with one crop, a proposed value/answer and confirm/correct/unclear controls. Anish can review when convenient. Unanswered packets do not pause implementation, generation, calibration or demonstrations. Independently reviewed findings are an additional evaluation stratum, not a prerequisite for the project to function.
