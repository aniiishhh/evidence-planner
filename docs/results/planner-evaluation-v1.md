# Frozen numerical and hybrid planner evaluation, v1

October 15, 2026. The numerical/hybrid study is complete. The project remains active: source QA, final vector/reuse studies, broader chart/diagram evaluation and final delivery are separate requirements.

The planner used **1,276 calibration requests** on seed 20261, then **1,276 evaluation requests** on seed 20267. Calibration and evaluation use different filter templates and result limits. Two data tracks each contain nested 1K/10K/25K/50K observations. All request lists were frozen before final fitting; physical storage tuning preserved their exact contents. Fitted models were written before evaluation timings were read.

The study checked **72,519 physical executions** against independent expected answers: SQLite supplies numerical ordering/aggregates and configuration-level hybrid references; fresh-process checks reuse those verified expected answers. Every exact result agreed. Five warmed repetitions and one warmup are retained per eligible access path. Raw selected-plan, planning, hydration and rule timings are also retained. These repetitions are not additional independent accuracy examples.

## Results at 50K observations

Totals are sums of per-query median times within each predeclared stratum. Planner/rule totals include their selection overhead and actual evidence reads. Fixed strategies include the same evidence-read cost; the strongest universally applicable fixed strategy is chosen separately for each stratum.

| Data track | Query family | Requests | Cost planner, ms | Best fixed, ms | Simple rule, ms | Best fixed / planner |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Controlled crossover | Numerical | 85 | 70.07 | 261.06 | 76.26 | 3.73× |
| Controlled crossover | Hybrid | 60 | 92.06 | 172.30 | 105.05 | 1.87× |
| Source-shaped simulation | Numerical | 102 | 112.62 | 300.41 | 108.29 | 2.67× |
| Source-shaped simulation | Hybrid | 72 | 96.36 | 437.77 | 62.42 | 4.54× |

The numerical planner selected P02/P04 47/38 times in the controlled 50K stratum and 36/66 times in the source-shaped stratum. Hybrid choices were P09/P10 46/14 and 50/22 respectively, using index nested loops. Hash semijoins remain measured alternatives even where they lose. Choices depend on statistics and fitted work costs, never a scenario-to-winner lookup.

![Measured scaling with planning and evidence costs](figures/planner-scaling-v1.png)

The simple rule beats the cost planner for source-shaped hybrid queries: 62.42 ms versus 96.36 ms at 50K. Planning alone costs 36.38 ms in that stratum. This identifies repeated estimation/statistics work as a useful optimization target. The numerical source-shaped rule also narrowly wins, while the cost planner wins both controlled 50K comparisons against that rule.

At 1K, planning overhead can outweigh execution savings. Controlled numerical queries cost 14.37 ms versus 13.58 ms fixed; controlled hybrid queries cost 14.18 ms versus 5.68 ms fixed. Source-shaped numerical and hybrid totals are 16.79/19.99 ms versus 16.60/11.66 ms fixed. These losing cases remain in the results and plots. No all-size or universal speedup is claimed.

## Estimates and scope

The interpretable models use nonnegative regressions over measured work: 2,860 numerical and 2,112 hybrid calibration samples. Estimated rows use metadata counts and score-rank bins; semantic selectivity uses the frozen configuration policy. Zero fitted coefficients reflect the current feature fit/collinearity, not proof that posting, sorting or setup work is free.

Median execution regret is 1.0 in each 50K stratum, while predicted milliseconds still have substantial error. At 50K, p95 absolute relative cost error is approximately 59%/31% for controlled numerical/hybrid alternatives and 82%/75% for source-shaped alternatives. Cardinality q-error uses an explicitly smoothed `+1` definition so empty/small populations remain defined. Full median/tail/worst errors and cases are in the JSON report.

![Estimated and measured costs, including misses](figures/planner-prediction-v1.png)

![Execution regret across the frozen requests](figures/planner-regret-v1.png)

Each stratum has equal per-query weighting. There is no favorable combined score across the sixteen track/scale/family strata. Generator families and the source profile are shared, so held-out templates, parameters and seeds support generalization only within that declared design. The source-shaped simulation fits accepted development-paper shapes; it is not a population model of scientific research or independent source accuracy evidence.

## Storage, startup and adaptation

A calibration-only investigation found repeated decompression of a 23.5 MB monolithic statistics block. [Per-group statistics](statistics-layout.md) remove that storage problem while preserving canonical data and all request lists. Both layouts and preliminary calibration runs remain in development history. Full evaluation uses the corrected layout with the original 8 MiB block-cache capacity.

Fresh-process measurements launch a new Python process and RocksDB handles for the first predeclared request in each stratum/family, five times each. They record process-wall time, resource loading, first selected execution, planning, hydration and peak RSS. Resource-load medians range from about 4.94 to 182.28 ms. OS caches are uncontrolled, so these are reopened-process measurements, not cold storage. Warm-process RSS includes loaded reference/dataset state and prior strata; fresh-process RSS is reported separately. Index build time and disk bytes are retained alongside query results.

The controlled adaptation exercise starts P03 on the rare-bottom workload, then switches after a fixed prefix budget of 1,318 rows. All five runs switch once and agree with SQLite. Median static ordered time is 12.23 ms, adaptive time 6.77 ms, and direct P02 time 0.37 ms. Transition setup plus the first fallback candidate takes roughly 0.008–0.119 ms and is already included in total time. Sunk work and deduplication are retained.

The stale cost planner already selects P02 for this query. The ordered start is deliberately forced to demonstrate and verify adaptive recovery; it is not presented as a naturally selected plan or an improvement over direct postings.

## Runtime and reproduction

The live dashboard now loads the completed evaluated numerical/hybrid model only when its descriptor/model hash and runtime implementation match. Its real-paper text/ANN quality evidence remains a separately labeled development calibration. Live checks preserve P02/P04 numerical and P09/P10 hybrid crossovers and exact source extrema with evidence.

```sh
uv run python scripts/build_realistic.py --seed 20261 --seed 20267
uv run python scripts/freeze_workloads.py
uv run python scripts/evaluate_planner.py --phase calibration
uv run python scripts/evaluate_planner.py --phase fit
uv run python scripts/evaluate_planner.py --phase evaluation
uv run python scripts/evaluate_reopened.py
uv run python scripts/evaluate_adaptive.py
uv run python scripts/summarize_evaluation.py
uv run --no-project --python 3.12 --with matplotlib==3.10.7 python scripts/plot_evaluation.py
```

The plotting runtime is isolated from benchmark dependencies. Figures are exported as PNG, SVG and PDF and were visually checked. Reusing complete runs verifies protocol, dataset, model and implementation bindings; a changed binding requires a separately preserved run version. Resumable request execution uses deterministic per-request randomization.

Durable records: [protocol](../evaluation/planner-protocol-v1.json), [workload hashes](../evaluation/workloads-v1.json), [fitted model](../evaluation/fitted-model-v1.json), and [measured results](planner-evaluation-v1.json). Complete raw reports/checkpoints live under ignored `artifacts/evaluation/v1/`. Backend/library versions are recorded in each report. Pending source review does not gate this study or continued implementation.
