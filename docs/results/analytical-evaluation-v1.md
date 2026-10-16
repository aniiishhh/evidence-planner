# Thresholds, range pages and differences: separate v1 study

New analytical variants extend P01–P04 without changing the completed numerical/hybrid, vector or reuse implementations. The API, natural-language entry and CLI execute the same typed contracts. Literal bounds are applied before ranking/aggregation. Range selection returns exact pages with continuation tokens bound to the generation, scope, filters, interval, order and page size. Two explicit operands are subtracted in code using exact rational arithmetic over canonical stored decimals. Absolute subtraction of percentages reports percentage points; relative change reports `100 × (left − right) / right`. An ambiguous single configuration is refused; an empty mean or zero relative reference produces an explicit undefined result.

## Frozen experiment

192 calibration requests and 192 evaluation requests cover eight templates in four tracks. Controlled/source-shaped calibration and evaluation use different seeded 50K generations. The real automatic corpus and audited fixture use different seeded requests and bounds over their existing records, so those tracks hold out requests, not new papers. All requests and the protocol were frozen before fitting. Three randomized plan-order repetitions give warm local execution medians. No source-QA scoring labels are used.

Across the two splits, **1,892 independent SQLite/high-precision decimal checks** cover every request/path during warmup, second pages when present, and the selected evaluation route. There are separately 4,608 timed path executions. The checks validate stored-record execution, not extraction truth.

| Track | Chosen routes | Fastest routes | Within 10% | Chosen execution + planning | Best fixed execution |
| --- | --- | --- | --- | --- | --- |
| automatic | P02: 33, P04: 15 | P02: 35, P04: 13 | 48/48 | 1.944 + 3.199 ms | P02: 2.432 ms |
| controlled | P02: 16, P04: 32 | P02: 16, P04: 32 | 48/48 | 100.419 + 7.354 ms | P04: 164.490 ms |
| fixture | P02: 30, P04: 18 | P02: 31, P04: 17 | 48/48 | 1.798 + 2.986 ms | P04: 2.029 ms |
| source_shaped | P02: 12, P04: 36 | P02: 12, P04: 36 | 48/48 | 7.332 + 4.775 ms | P04: 9.877 ms |

Every evaluation choice is within 10% of the fastest measured path; this is a descriptive finding on this frozen workload. The 50K controlled workload totals 107.772 ms including planning, versus 164.490 ms for fixed P04, about 1.53× faster. Planning overhead reverses the benefit on source-shaped and small real-source/fixture groups: those totals lose to a fixed path. Evidence hydration and HTTP/model interpretation are outside these operator totals and are shown separately in live requests. Do not present this extension study as an end-to-end speedup on all datasets.

Controlled broad-range queries choose P04 four times and P02 twice; bounded extrema choose P04 four/P02 two. Other templates can have one appropriate winner. P01/P03 never win this workload and are retained as measured alternatives. There is no quota, random selection or forced rotation.

## Estimation and costs

Value-bin min/max, endpoint frequencies and distinct counts are built offline from the covering index, bound to the immutable corpus and legacy rank statistics. The sidecar is never built inside a query. It interpolates interior values and combines metadata marginals; correlated conjunctions and cursor ties can cause cardinality error. Estimates cannot change answer membership. The measured nonnegative model charges scans, fetches, postings, exact arithmetic, heap work and setup/seek terms where supported by fitting. Legacy P11/P12 entries are inapplicable to these new contracts.

Absolute latency prediction error has median 0.0372 ms and p95 1.2818 ms across 768 candidate predictions. Among nonzero estimates, multiplicative error has median 1.74× and p95 7.98×. **48 predictions are zero**, because unconstrained setup terms fitted to zero and estimated input work is empty. Zero estimates are excluded from multiplicative error, not replaced with an invented floor. Good route selection here does not imply precise time estimates, especially on small groups. These losses were not used to refit the model.

| Statistics sidecar | Build time | Serialized bytes |
| --- | ---: | ---: |
| controlled-calibration | 176.86 ms | 423,192 |
| controlled-evaluation | 178.03 ms | 423,142 |
| source_shaped-calibration | 366.46 ms | 10,323,455 |
| source_shaped-evaluation | 377.27 ms | 10,297,707 |
| automatic | 9.39 ms | 304,674 |
| fixture | 0.40 ms | 7,088 |
| live-mock | 182.72 ms | 423,144 |

Sidecar bytes are serialized JSON size, not a measured process-memory increase. Builds occur once per generation; no amortization benefit or cold physical-I/O performance is claimed. Raw costs, work, trial times, fixed-plan totals and route losses are preserved.

## Reproduction and runtime

Protocol: [`analytical-protocol-v1.json`](../evaluation/analytical-protocol-v1.json). Durable numerical summary: [`analytical-evaluation-v1.json`](analytical-evaluation-v1.json). Raw workload, statistics, calibration/model/evaluation files: `artifacts/evaluation/analytical-v1/`. The script refuses to overwrite a frozen workload/model/completed evaluation. Existing input generations must be built first.

```sh
uv run python scripts/evaluate_analytical.py freeze
uv run python scripts/evaluate_analytical.py calibrate
uv run python scripts/evaluate_analytical.py evaluate
```

Model SHA-256: `328fcb4246c6b34d9f3335d2d74014bec11cc36dc1e83f09097d90826f8e8646`. Runtime activation checks implementation, workload, model, report and generation-specific sidecar hashes. Unmatched calibration/statistics use an explicit exact full-scan fallback with unavailable estimates. Existing physical-study hashes remain unchanged.

Natural-language range pages use ten records by default; the typed API supports page sizes up to 1,000. The browser provides next/previous navigation, arithmetic operands, sample source evidence and all-path agreement checks. Literal parsing supports common threshold/range phrases and a bounded difference grammar; arbitrary query-language accuracy remains unestablished. Semantic predicates combined with these analytical operations are explicitly unsupported in this version.
