# Local application audit — November 8, 2026

Feature branch: `codex/application-testing-improvements`. Frozen 80-question results and original estimator studies were not overwritten. This report is a local development audit, not a new score for that benchmark.

## Providers and restoration

Fresh OpenRouter and Voyager requests returned HTTP 200. OpenRouter served the configured DeepSeek/InferenceNet identity. Voyager returned 2,560-dimensional Qwen embeddings matching the stored endpoint/model contract and numerical compatibility anchor. No model names or credentials were changed.

The restored corpus has 100 papers, 28,001 measurements and 22,621 vectors. All PDFs and five mock generations were accessible. Source PDFs/crops were relocated into the checkout so resolved paths satisfy existing source-boundary checks; other large assets remain linked to the verified extracted archive folder. Keep that folder available. No second copy of the databases was made.

## Live question diagnostics

The eight-case smoke run and two supplemental questions exercised these requests through the running HTTP API, with equivalent-route measurement enabled:

| Case | Selected routes | Application answer status |
| --- | --- | --- |
| chart | P05 | grounded_candidate |
| explanation | P05 + P05 | grounded_candidate |
| grouped_mean | N_ORDER | executed_facts |
| linked_cost | P05_POST + P05_POST | grounded_candidate |
| linked_walt | P06_POST | partial_evidence |
| mixed_explanation | P05_POST + P05_POST | grounded_candidate |
| sum | N_ORDER | executed_facts |
| unsupported_population | — | clarification |
| corpus_discovery | P06 | grounded_candidate |
| missing_count | N_POST | executed_facts |

Final selected operation counts: `N_ORDER` 2, `N_POST` 1, `P05` 3, `P05_POST` 4, `P06` 1, `P06_POST` 1. One question can produce multiple operations. No scan references were selected in ordinary execution. All six primary routes appeared without quotas.

Application status is not an independent correctness grade. Manual checks confirmed the AutoWebWorld total of $447.37, its four stage costs, and SkillWeaver synthesized-skill bars above the baseline on all five shown websites. Synapse missing-count output was 0 over 104 examined task entries, agreeing with the separate scoring reference. The unsupported whole-corpus mean was blocked before execution.

WALT linked evidence originally failed the numeric-token validator because “Table 1” was treated as an unsupported measured value. Source-backed table identifiers now pass while invented references and new scalar values remain rejected. The live answer retains supported text and measurements, but remains partial because some chart coverage was unreadable.

A large domain-cost table previously crowded the small stage-cost table out of the writer packet. Region-balanced sampling now retains relevant small tables without altering database populations. The explicit stage-cost explanation succeeds. The broader linked-cost wording can still favor website examples rather than the aggregate breakdown; no full-completeness claim is made. The UI explicitly reports that its explanation used 24 of 192 retrieved values.

**Remaining coverage failure:** the corpus planning/tree-search request asked for at least two approaches but retrieved only WebOperator evidence and described one framework. Its compiled scope correctly covered the corpus and used P06; top-k source concentration lost diversity. Automatic review approved the draft, demonstrating that source support does not establish request completeness. Source-diverse retrieval and an explicit multi-approach coverage gate remain future work.

## Local estimator

Selected family: `nonnegative_linear`. There were 137 successful operation/state cases from a 120-program workload, plus one retained refusal. Three repetitions per route/state; warm and one-second-gap states. Source groups and all their states stayed in one inherited split. Train fitted models; tune selected among three fixed families; test did not choose the family or parameters.

| Held-out diagnostic | Old-machine reference | Local model | Unfitted routing |
| --- | ---: | ---: | ---: |
| Cases | 49 | 49 | 49 |
| Median prediction factor | 2.23× | 1.26× | work units, not time |
| p95 prediction factor | 4.16× | 5.97× | work units, not time |
| Fastest selected | 43/49 | 47/49 | 47/49 |
| Within 20% of fastest | 46/49 | 49/49 | 49/49 |

**Typical prediction accuracy improved; tail prediction accuracy worsened.** Local route choices matched unfitted routing on this held-out slice, so this is not a routing speedup over that fallback. The old model was only an offline reference, not a compatible deployment on this machine. The local model passed the stated median-error/route-runtime activation gate; that gate does not require better p95 errors.

The first local rollout exposed untrained reference scans being selected at falsely low cost. Normal execution now excludes reference routes; explicit comparison can still execute them. Models declare calibrated routes, and unmeasured routes receive no fitted millisecond forecast. Measurements were repeated after this correction in a separate v2 directory. The earlier run remains preserved. The repetitions/folds were inspected during development, so this is not an independent blind performance claim.

Raw v2 protocol, samples, candidate and report: `artifacts/local-estimator-2026-11-08-v2/`. The model is bound to this data/index/implementation environment and four FAISS threads. No LLM/network time was used as the database target.

## Mock correctness and scaling

Each scale ran seven physical cases: MAX, mean, missing count, scoped/global semantic retrieval, and scoped/global linked retrieval. The three numerical expectations came from independently generated truth queried through SQLite, including exact-rational means. Retrieval alternatives had to agree exactly. All 28 scale probes passed. Twelve additional capability/unknown-membership oracle cases passed at 1K on seeds 5101 and 9111.

One excluded warmup and five measured repetitions per route give the following MAX diagnostics:

| Measurement candidates | Linked records | Scan p50 / p95 ms | Posting p50 ms | Ordered p50 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 4,626 | 167.18 / 182.44 | 23.51 | 0.36 |
| 10,000 | 46,260 | 1645.32 / 2509.25 | 23.36 | 0.46 |
| 25,000 | 115,650 | 3854.97 / 5397.07 | 23.03 | 0.45 |
| 50,000 | 231,300 | 7729.98 / 10829.58 | 23.10 | 0.44 |

The first study has a fixed numerical population while global scan work grows with corpus size. These are diagnostic shared-laptop, resident-index timings; five samples do not establish stable tail latency. Auxiliary verification overlapped parts of the mock run. Startup validation is outside the route timers. Application record/vector counters are recorded, not physical disk I/O. Stored document vectors drive retrieval probes: this is not a natural-language or scientific answer-accuracy benchmark.

## UI and checks

The UI now distinguishes an answer, a partial answer, source-only results and rejected wording; retains supported partial sentences; shows elapsed time without inventing live stage progress; discloses measurement sampling and cached answer wording; and explains non-executed clarification separately from an interrupted execution. Chart omission diagnostics distinguish count/byte budgets from unavailable source crops.

129 focused tests passed, including independent route-selection/calibration checks and the source-reference regression. Ruff, JavaScript syntax and diff-whitespace checks passed. This is not a claim that the full historical suite passed. Repeated provider calls can replay caches; the smoke timings are not a controlled fresh-inference speed comparison. The initial fresh calculation cases spent several seconds in interpretation while database execution was milliseconds.

Run instructions: [local development](../local-development.md). Raw live traces and model/route diagnostics: `artifacts/local-audit-2026-11-08/final/` and `supplement/`. No new overall 80-question accuracy result is claimed.

Browser verification confirmed the partial-answer content and caveats remain visible, arrow-key access to the compiled-query tab works, and the page has no horizontal overflow at the observed 568-pixel viewport. An explicit real-corpus scan comparison agreed with indexed outputs and took about 5.13 seconds of separately reported comparison work, while the selected indexed execution took about 2.75 ms. Screenshots are saved in `artifacts/local-audit-2026-11-08/screenshots/`.
