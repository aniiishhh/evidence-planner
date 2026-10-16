# Frozen reuse and maintenance evaluation

Summaries and full-query caches now have measured setup/payload costs. They no longer inherit a zero estimate from the numerical scan model. The common planner probes exact generation/policy entries during planning, charges that work, and selects among the valid numerical and reuse alternatives. Existing non-reuse numerical, hybrid and vector operator files and their v1 evidence remain unchanged.

Live checks demonstrate both outcomes: a selective numerical query changes from P02 postings to P12 on its identical repeat; a broad ordered top-k stays on P04 after a cache entry exists. The natural-language dashboard shows saving time separately, keeps three visible examples and leaves advanced controls collapsed. The CLI uses the same verified runtime model loader.

![Measured routing by cache state](figures/reuse-route-distribution-v1.png)

## Protocol, measurements and correctness

The [protocol](../evaluation/reuse-protocol-v1.json) and [requests](../evaluation/reuse-workloads-v1.json) were frozen before timing. The study uses controlled and source-shaped 10K/50K datasets with the prior numerical study's independent seeds and filter templates. Selection keeps all specified populations, five aggregate functions and two ranking limits per population; values and measured winners never select cases. There are **154 calibration and 154 evaluation queries**, each observed in four states: cold/no matching entries, summary-only, query-cache-only and both. These are **1,232 state/query instances** and **47,960 SQL-checked lifecycle executions**, with extra construction, maintenance and reopen checks recorded separately.

One warmup and seven repetitions measure applicable alternatives in shuffled order. Every exact alternative agrees with independent SQLite; MIN/MAX source witnesses are checked through independent ordered SQL. Selected executions are checked after their timing finishes. Query totals include planning and evidence hydration. Population wall time includes statistics/execution and persistence; internal operator timers alone do not establish construction cost. A single summary supports count/sum/mean/min/max for the same complete population. Cache entries require the complete identical numerical query.

The first new reuse attempt accidentally timed its SQL reference/check inside selected-query totals. That entire attempt, source snapshot and fitted model are preserved under `artifacts/evaluation/reuse-v1/development-history/sql-inside-planner-timer/`, with hashes in [the repair record](reuse-measurement-repair.json). The timer boundary was corrected, a deterministic slow-checker regression test added, and calibration/fitting/evaluation restarted. Requests, data, production cost features and winner-selection rules were unchanged. The earlier numerical/hybrid and vector studies already checked outside their timers. The repaired evaluation reuses the original held-out requests; it is not presented as an untouched new question set.

The [reuse model](../evaluation/reuse-fitted-model-v1.json) fits 528 calibration-only samples. Separate nonnegative setup and payload-byte coefficients are frozen for P11/P12 before evaluation. Base P01–P04 costs retain the completed numerical v1 weights. Stored payload length is discovered through the actual planning probe; a planning context prevents duplicate entry probes during enumeration/scoring. Execution still pays its own validation/entry reads. Payload counters describe operator payloads and explicit planning probes, not a census of every RocksDB metadata get or physical disk I/O.

## Results at 50K observations

The totals below sum per-query medians in each state. These warm totals exclude initial construction, which is evaluated separately. The best fixed plan is the fastest universally applicable single strategy in that state and includes evidence hydration; it does not pay planning overhead.

| Track | State | Chosen routes | Planner total | Best fixed total |
| --- | --- | --- | --- | --- |
| Controlled, 35 queries | Cold | P02:13, P04:22 | 52.02 ms | P04:108.10 ms |
| Controlled | Summary ready | P02:2, P04:14, P11:19 | 8.55 ms | P04:108.37 ms |
| Controlled | Query cache ready | P04:10, P12:25 | 5.15 ms | P12:3.34 ms |
| Controlled | Both ready | P04:10, P11:19, P12:6 | 5.67 ms | P12:3.27 ms |
| Source-shaped, 42 queries | Cold | P04:42 | 97.39 ms | P04:100.77 ms |
| Source-shaped | Summary ready | P04:24, P11:18 | 6.79 ms | P04:100.71 ms |
| Source-shaped | Query cache ready | P04:17, P12:25 | 6.53 ms | P12:4.39 ms |
| Source-shaped | Both ready | P04:17, P11:9, P12:16 | 7.13 ms | P12:4.37 ms |

Cold source-shaped requests all select P04. Its separate selected/alternative timings differ because of timing noise and execution order; that row is not evidence of a routing benefit. Cold controlled requests do cross over between P02/P04. Warmed states add P11/P12, while cheap extrema and small populations can keep ordinary indexes. Identical query text changes route only when relevant state or requirements change. There are no routing quotas or forced alternation.

An always-warm fixed P12 strategy wins workload totals in the cache-ready states. The cost planner's selection overhead and some route misses outweigh its operator savings there. At 50K, planning alone totals 2.13–3.09 ms in cache/both states. Median execution-plus-hydration regret is 1.0; p95 is approximately 1.00–1.13 across these 50K states. Relative prediction errors and all 10K results remain in [the durable JSON](reuse-evaluation-v1.json). No favorable-state pooling is used to promise an overall speedup.

## Construction and amortization

![Construction and repeated-hit costs](figures/reuse-amortization-v1.png)

Each query has explicit construction-plus-hit versus repeated fresh-execution costs for 1/2/5/10/50 lookups, and separate operator-only and planner-inclusive break-even calculations. These are independent per-query scenarios; a shared summary's whole construction cost is charged to each scenario rather than silently amortized across other functions. They are not summed as an actual workload total.

At 50K, among queries with positive operator savings:

| Track | Operator | Median break-even | Range | Queries with no positive hit saving |
| --- | --- | --- | --- | --- |
| Controlled | P11 summary | 6 lookups | 1–1,065 | 5/25 |
| Controlled | P12 query cache | 2 lookups | 1–51 | 7/35 |
| Source-shaped | P11 summary | 2 lookups | 1–4 | 12/30 |
| Source-shaped | P12 query cache | 2 lookups | 1–12 | 15/42 |

The break-even is the first integer hit count for which construction plus hits is strictly cheaper. Undefined/no-saving cases remain present. Building a full summary to answer an already cheap MIN/MAX can fail to pay back; a warm lookup timing alone would hide that result. Population choices, wall times and logical construction work are retained per group. Automatically saving an API result is a visible workload policy, not a claim of an optimal future hit-rate or cache-admission model.

## Weighted roll-up and invalidation

A new P11 constructor combines complete disjoint `agent_kind` summaries. It verifies the full nonnullable generation domain, identical residual/conflict/scope policies, distinct partitions and complete child entries. Parent mean is total sum divided by total count; MIN/MAX preserve stable source witnesses. It refuses missing/overlapping/mismatched partitions and an existing parent entry.

The roll-up fixture is separately labeled: configuration-ID hashes create unequal fictional machine/human/unknown partitions, applied consistently to configurations and observations. Values are unchanged. This demonstrates aggregation mechanics, not actual prevalence. On the source-shaped 50K fixture, child counts are **671/1,108/205**. The correct pooled mean is **28.73894**; the unweighted average of group means is **28.85723**. The parent reads three child summaries and scans zero observations. Parent construction takes about 0.19 ms, while building those children takes about 29.14 ms; child construction is not treated as free. Some smaller selected populations have empty partitions, which remain visible and contribute zero count.

Maintenance checks prove:

- Same-population aggregate functions reuse the complete summary; uncovered filters and changed conflict policy miss.
- Different k/direction and reporting-versus-comparison scope cannot inherit an incompatible numerical result.
- Old cache/summary bytes physically copied into a changed corpus generation remain ineligible, even with reuse-kind markers present. Fresh fallback answers still match SQL.
- Reopened RocksDB handles retain 12 valid reuse hits per stratum, 96 across both splits. This is a handle-reopen check with uncontrolled OS caches, not cold-disk measurement.
- Changed frozen semantic policy generations use P09/P10 and never consume numerical P11/P12. Mismatched generations are rejected. Whole-query semantic/hybrid caching is not implemented by the numerical cache; configuration-level semantic decision reuse remains separate.

Private study indexes and maintenance fixtures isolate all mutations from live and prior evaluated indexes. Initial private index builds are recorded at roughly 0.93–5.56 seconds; these are reused during the measurement-boundary repair rather than mislabeled as fresh builds. Reopened main-store loading ranges roughly 9–216 ms. Peak process RSS reaches about 1.0 GB and includes previous strata, references and maintenance fixtures. Disk totals explicitly include changed-generation and roll-up fixture indexes. These are warm local CPU measurements, not general storage hardware conclusions.

## Runtime and reproduction

Runtime activation requires the complete matching reuse model, four matching evaluation reports, unchanged package implementation/workload hashes and the same evaluated base numerical model. The dashboard's API saves complete numerical results after execution when `cache_result` is true, reports that persistence cost separately and includes it in request time. Existing entries may still lose to a cheaper indexed path. API comparisons include eligible P11/P12 and ordinary numerical alternatives. Sum/mean comparisons permit the same bounded floating-point tolerance as independent SQL; integer counts, extrema and stable IDs remain exact.

```sh
uv run python scripts/freeze_reuse_workloads.py
uv run python scripts/evaluate_reuse.py --phase calibration
uv run python scripts/evaluate_reuse.py --phase fit
uv run python scripts/evaluate_reuse.py --phase evaluation
uv run python scripts/evaluate_reuse.py --phase summary
uv run --no-project --python 3.12 --with matplotlib==3.10.7 python scripts/plot_reuse.py
uv run evidence serve --warm-ann
```

Frozen numerical datasets/models are prerequisites. Matching complete checkpoints are reused; changed bindings require preserving a new study version. CLI `query`/`explain`/`hybrid`/automatic `search` now load the same verified models as the dashboard; explicit numerical overrides are labeled. CLI materialize/cache output includes wall population cost. Live API/browser checks verify P02→P12 repeats, a P04 cache bypass, correct results, saving-cost display, three examples and collapsed advanced controls. All **71 pytest tests**, Ruff and JavaScript syntax checks pass; figures were visually inspected.

This finishes the current numerical reuse/maintenance study. Source QA, broader charts/diagrams and method links, remaining threshold/range/difference operations, new confirmation for later optimizer tuning, end-to-end baselines, clean rebuild orchestration and the final report remain active project work.
