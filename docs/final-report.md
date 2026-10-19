# Evidence Planner: pilot report and corpus rollout

**Natural visual questions, v2:** source-backed label references and per-observation rejection reduce chart-reading validation failures; one checked wording repair is available for visual answers. A frozen 26-question natural-language revision scored 14/26 complete, 1 partial, 4 wrong and 7 unanswered, versus passage-only RAG's 5/26 complete. The intended chart yielded valid observations on 18/26 questions; that measures coverage, not correctness. Source/intent compilation and reversed comparisons remain unresolved, so the 90% complete-answer target is not met. The unchanged estimator selected exactly fastest on 45/49 operations and within 20% on 48/49; all alternative outputs agreed. A general assessment correction removed unrequested numerical-detail requirements for both systems, retaining initial labels. Questions/references changed from v1, so the scores are not a controlled before/after comparison. One stalled annotation was excluded before prediction; no answers were rerun. [Natural visual results](results/visual-evidence-v2.txt).

**Visual/chart category assessed separately:** 27 image-grounded questions across 27 papers, with two disputed references excluded from both systems in a paired view. Engine: 10/25 complete (40%), versus 0/25 for passage-only RAG. The expected chart was retrieved on 22/27 questions, but produced accepted visual observations on only 13/27. Chart-reading validation, source discovery and answer synthesis remain substantial weaknesses. The unchanged estimator chose exactly fastest on 50/53 actual operations, within 20% on all 53, with agreement across every alternative; routes selected were P05 38, P06 14, N_ORDER 1. Automated reference checking/judging is fallible; the original 257-case results below are unchanged. [Visual results and limitations](results/visual-evidence-v1.txt).

**Estimator follow-up complete.** Production now uses a portable Extra Trees latency model plus train-only calibration for execution after inference/network pauses. All 397 saved execution steps from 247 QA questions were replayed; ten questions had no executable program. On 37 remaining held-out post-idle operations, median prediction error is 1.17x, 35/37 predictions are within 2x, and 34/37 choices are exactly fastest. A deliberately curated physical demonstration uses six routes five times each. Full-workload results include training cases; held-out results and the failed hot-only idle diagnostic are separate. Unchosen global-search costs after idle remain less accurate. [Detailed plain-text results](results/estimator-refresh-v1.txt), [state study](results/estimator-state-v1.json), [demonstration](results/planner-demonstration-v1.json).

**Expanded text-only comparison:** fresh passage-only DeepSeek RAG scored 173/257 strict successes (67.3%), versus 218/257 (84.8%) preserved engine answers with the verified reference erratum. Numerical questions: 7/60 versus 53/60; method questions favor text RAG, 84/90 versus 72/90; figure-caption context also favors text RAG, 75/76 versus 72/76. These are automatic development judgments, not human gold or chart-coordinate accuracy. Two baseline run errors remain included; one call's cost is unavailable. Timing/cost comparisons use separate runs and exclude offline work and judging. [Full comparison](results/corpus-text-rag-v2.json).

**October 19, 2026: corpus rollout complete.** The verified 100-paper RocksDB/FAISS generation contains 251,514 canonical records, 28,001 measurement candidates, 15,094 passages and 22,621 vectors. All 35,139 original pilot records are unchanged. Only 7,852 numeric index entries are executable: unresolved units, missingness, chart attribution and ambiguous claims remain explicit. Retired storage cleanup removed 7.15 GB; current mocks and source dependencies remain.

One frozen assessment used 231 new automatic development questions plus 26 pilot controls. Raw strict outcomes were **197/231 (85.3%)** and **20/26 (76.9%)**, with median query latency **7.27 s** and **9.35 s**. Reported query-model cost was **$0.82** across all 257 questions, excluding ingestion, embeddings, attributes, QA generation and judging. A separate exact arithmetic/membership audit found one incorrect reference population and verified the engine answer, giving a minimal adjusted new-question count of **198/231 (85.7%)**. The frozen inputs, predictions and raw labels remain unchanged. These are fallible automatic development assessments, not independent human gold. [Results](results/corpus-evaluation-v1.json), [reference audit](results/corpus-reference-audit-v1.json).

The expanded estimator used 13 calibration, four tuning and seven held-out physical probes; it selected the fastest route on **6/7**, with five routes used and a 1.47x median prediction factor. The sample is small, warm, and includes a losing hybrid case. In actual QA, most recorded selections were P05 (313/397), reflecting the method/caption-heavy workload rather than balanced route usage. [Estimator study](results/corpus-estimator-v1.json).

Remaining weaknesses are source/population selection, support-check rejections and incomplete synthesis. Compound multi-source questions produced only one complete and four partial answers. New figure-context questions mainly assess caption explanation, not coordinate extraction. Many source values still lack established units. No accuracy-target retry loop or new paired RAG comparison was run; UI polish is deferred. Full status and run/resume instructions: [corpus rollout](corpus-rollout.md). The earlier 15-paper findings below remain historical.

Historical October 18, 2026 checkpoint. The then-active pilot was a **15-paper evidence database**, with RocksDB records/indexes, real FAISS embeddings, a cost-based physical planner and a natural-language dashboard. The original [proposal](../Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf) supplies the database goal. The 100-paper collection remains historical; a broad reliable research assistant is not yet achieved.

**Subsequent compiler follow-up:** Typed executable conditions now enforce exclusions; independent numerical translations run concurrently, while exact normalization avoids disagreements over redundant outputs. Full source-family populations follow verified continuation links. Small charts re-render from pinned PDFs at higher resolution. A selected 15-question check yielded **10 complete, 3 partial, 2 unanswered**; complete results on its 13 previously assessed questions rose from 4 to 8, preserving all four previously complete controls. The two new phrasings worked. Numerical-case median changed from 8.72 s to 5.25 s; the entire matched set changed only from 8.42 s to 8.05 s. These small fresh-response timings include model/network and repair variation, not a controlled universal speedup. One of three serial/parallel controls was slower. 125 focused tests and lint passed. [Results, failed excerpt experiment and unresolved evidence gaps](results/compiler-followup-v1.json). The extra excerpt experiment was rolled back; no full pilot rerun or new 90% claim. The consolidated assessment below remains intact.

**Latest consolidated assessment — finish part 6:** The unchanged production pipeline and passage-only text RAG baseline used the same DeepSeek model on 26 pilot questions plus four fresh prompts. The full pilot has **15 complete answers, 2 correct refusals, 4 partial, 1 wrong and 4 unanswered**: **17/26 (65.4%)** strict successes, versus **7/26 (26.9%)** for text RAG. Both systems completed or correctly refused 2/4 fresh prompts. Combined: **19/30 versus 9/30**. Median end-to-end latency: **7.43 s versus 2.07 s**. Text RAG uses one call and only stored prose, not full-PDF multimodal context. This table/chart-heavy pilot favors structured evidence access; it does not prove superiority to a full-PDF model. [Frozen protocol, individual ratings, timing and stage analysis](results/finish-part6-v1.json).

**The 90% target remains unmet.** A machine-only ranking incorrectly included Human; free-text conditions were not executable despite agreement between translators. Four pilot requests withheld results on compiler disagreement. New multi-paper phrasings failed source scope or literal-excerpt validation. Remaining source gaps include units, capability ownership and near-equal bars. This was one fresh-response assessment, with no scoring retries or production changes; coding-agent development review is not independent human evaluation. Work stopped before part 7. Repair typed condition coverage and bounded compilation brittleness before final packaging.

Latest scoped changes: [finish checklist parts 1–2](finish-checklist.md) improve retrieval and numerical population/operand compilation. [Part 2 evidence](results/finish-part2-v1.json) records three complete and three qualified partial targeted outcomes, agreement across eligible numerical routes, 104 focused passing tests and lossless schema reductions of 23–69%. Unit/ownership/source-identifier gaps remain explicit. These checks do not replace the consolidated QA below. Runtime changes invalidate the old fitted-model binding, so current planning uses analytical work estimates pending checklist item 5. The bounded estimator results below describe the earlier bound implementation.

Part 3 now adds bounded source-image reading and review ([results](results/finish-part3-v1.json)): two complete chart answers, one partial category answer and one correct exact-coordinate limitation in four development checks; 92 focused tests passed. Small-bar perception remains unreliable. No corpus reingestion or new full QA score is claimed.

Part 4 provides bounded multi-source execution and conservative numerical compatibility checks ([checkpoint](results/finish-part4-v1.json)). The follow-up uses literal source-focused question fragments, validates numerical populations before execution, preserves every numerical configuration variant in deterministic answers, and explains unavailable quantities without proxies. The latest four targeted questions produced two complete answers, one safe unavailable-data explanation and one partial alternate-wording diagnostic. The complete arithmetic query returns 447.37 USD and all five known comparison-model sizes; the diagnostic's narrowed population is rejected. Eighty-four focused tests and lint passed; nine alternative executions agreed. This is a targeted development check, not consolidated pilot accuracy. No verified pooled real-paper ranking is claimed; part 5 has not started.

Part 5 refreshes local cost estimation for the changed runtime: metadata and payload/fan-out features are shared across candidates; full operator-result timing includes materialization and assembly. A small nonnegative regression was selected over log-ridge using tuning data only. The real/1K/50K held-out route study achieved 19/20 choices within 20% of the fastest eligible route, with median prediction factors 1.27x/1.58x/1.17x. Five routes were selected, and all physical signatures agreed. One 1K hybrid choice is 1.86x slower than its oracle alternative; a real hybrid prediction is 14.73x high, and planning overhead can defeat a good fixed route. The learned policy does not universally beat the analytical heuristic. [Report, fixed-route comparisons and qualifications](results/finish-part5-v1.json). Part 6 is now reported above; these are the preceding planner-study results.

## Active system

PDF/Docling source structure → bounded table/figure interpretation and source checks → immutable canonical evidence → RocksDB plus FAISS. At query time: source selection → independent typed-program agreement for numbers → eligible plans/cost estimates → execution → deterministic arithmetic or reviewed, cited prose. Numerical answers preserve raw values, units and source configurations. Unknown ownership/missing evidence stays explicit.

The active generation has **35,139 records**, including **4,527 measurements**, **985 configurations**, **2,240 passages**, **3,256 genuine vectors**, 291 source-local capability properties and 303 memberships. Native PDF geometry contributes 58 qualitative bar relationships. Images/crops remain source-linked files. Unprinted chart coordinates and unsupported dense-chart readings are not exact numerical facts.

The new engine uses N_SCAN/N_POST/N_ORDER for numerical access; P05/P06 for exact subset-first/global-first vector access; and posting/scan source joins for hybrid retrieval. Capability predicates execute as semijoins. Grouping, counts, means, distinct, thresholds, paired arithmetic and row-aligned comparisons are code operations. The old twelve-family planner is a separate historical experiment, not twelve active choices for every question.

Default CLI and HTTP startup now select the revamped engine. Shared storage/vector/provider utilities are retained; the legacy dispatcher and answerers are outside the default query path. Generation-bound ingestion modules remain preserved for reproducibility.

## Bounded estimator result

One pooled nonnegative calibration fit used 27 probes, separate from 19 validation probes across the real pilot and 1K/50K fictional datasets. Each eligible alternative executed twice in randomized order and its output signature agreed. Features include work counts, vector dimensions, source/materialization bytes, capability probes and positive route setup floors. Runtime models bind to operator/data identities.

| Dataset | Choice within 20% of observed fastest | Median prediction factor error | Median absolute error | Median planning time |
| --- | ---: | ---: | ---: | ---: |
| Real pilot | 6/7 | 1.265× | 0.151 ms | 0.371 ms |
| Mock 1K | 4/5 | 6.433× | 5.331 ms | 0.071 ms |
| Mock 50K | 7/7 | 1.733× | 1.025 ms | 1.436 ms |

**17/19** means the selected route took at most 1.2 times the fastest eligible measured execution on those probes. It does not mean answers were 89% correct. Choices total N_ORDER:9, P05:2, P06:3, P05_POST:4 and P06_POST:1. The model has real weaknesses: the 1K hybrid took 59.45 ms against a 9.24 ms prediction and a 37.21 ms faster alternative. Numerical predictions also understate some 1K/50K materialization costs. No repeated validation-driven refit is claimed.

These are reused development workloads and warm local operator/materialization measurements; inference/network latency is excluded and planning is reported separately. No global speedup or superiority to the strongest fixed strategy is established for this revamp. Raw report: `artifacts/revamp/final-costs-v1/report.json`; [saved-sample fixed/heuristic comparisons](results/bounded-planner-checkpoint-v1.json). The pre-existing work heuristic often chooses the same routes; small-data planning overhead can erase a gain.

## Earlier consolidated acceptance check

The updated 26-question development run yielded **17 complete, 3 partial and 6 failed** answers: **65.4% complete**, or **76.9% complete/partial combined**. The latter is a useful-response count, not complete-answer accuracy. The user’s approximate 90% target is not met. All three expected limitation decisions were correct; of 23 answerable questions, 14 were complete. Writer/API approval is not a quality score: the cost/time answer was accepted while declining to answer an answerable question. Prior targeted successes also regressed on continuation counting and paired operand resolution.

[Per-question review](results/pilot-acceptance-v1.json) preserves all 26 outcomes. It uses saved source references, source/configuration/operation checks and prose coverage, with a direct BAGEL chart-crop check; it is development assessment, not independent human gold. The user requested pausing after this assessment. No additional fixes or reruns followed.

## Earlier pilot QA and limitations

The complete 26-question development run recorded **12 executed API responses and 14 clarifications**. Of the 12, five were deterministic numerical outputs, four were accepted prose candidates and three prose outputs were withheld. These are status counts, **not accuracy**. Several failures occurred during source selection before reaching valid stored measurements. A separately recorded targeted follow-up checks a generic finite-source-ID schema and explicit reporting-paper scoping; its results must not be pooled into a fabricated fresh 26-question score. Subsequent targeted checks recovered continuation counts, paired arithmetic and distinct sizes. One initially accepted threshold answer wrongly included a human baseline: typed literal row predicates and exact same-block row joins repaired it, yielding only the two machine configurations at 15.05% and 16.37%. This error demonstrates why translation agreement alone is insufficient.

Working examples include stage-cost aggregation, grouped ablation means, source-supported planning membership and qualitative category comparisons. Remaining problems include inconsistent source-population interpretation, incomplete capability ownership/joins, missed narrative details, unsupported chart coordinates and cross-paper comparison semantics. Model agreement and valid citations do not prove complete semantic correctness. Human review is optional and has not established independent accuracy.

The 50K fictional dataset contains 231,300 linked records, 52,350 memberships and 10,200 genuine vectors. Seeded generated fields determine capability truth; independent SQLite checks cover relevant operators. This establishes execution on generated evidence, not real extraction quality. There is no measured >90% pilot-wide extraction result.

A fresh offline rebuild checked all 35,139 canonical records, 873 native columns and 3,256 vectors, with Decimal ordering and three exact neighbor probes. See [current rebuild evidence](results/revamp-rebuild-v1.json). This verifies physical reconstruction from saved inputs, not fresh extraction or answer quality.

The user confirmed Evidence and Planner views readable. API/JavaScript checks passed in earlier checkpoints; automated browser observation was blocked, so no automated visual pass is claimed. See [demo](demo.md), [run/restore instructions](replay-and-rebuild.md), and [current status](implementation-status.md).

---

The report below is preserved for its **historical implementation and frozen studies**. Its corpus counts, route families, speedups, QA scores and rebuild results do not describe the active revamped engine.

# Historical report — October 16 implementation

CSE 510 database implementation project. October 16, 2026. One implementer; human source review was optional. The project delivers a running cost-based query engine over RocksDB and FAISS, a natural-language visual explorer, measured crossover studies, and an explicit account of source-quality failures.

The main result is a **working planner with query-dependent physical choices**. At 50K observations it beats the best single fixed numerical/hybrid strategy on the curated mixed workloads. It loses to a simple rule on some source-shaped workloads and to a warm fixed cache in some reuse states. Final source answering remains much weaker than physical execution; the project does not establish a reliable general scientific assistant.

## What runs

Ask an ordinary question such as “What is the best success rate reported in the WebArena paper?” The app resolves the source region, validates a typed query, enumerates eligible physical alternatives, estimates their costs, executes the chosen path and displays source evidence. Table/figure numbers and extraction IDs are optional references, not required user input. Unclear benchmark/metric questions may need clarification.

The interface starts with one question box and exactly three examples. Results come first; Planner and Query details expose operators, predictions versus timings, counters, coverage and JSON. Sources retain original crops. Mobile and keyboard use are supported. More examples and technical settings stay collapsed after execution.

## Database design

The canonical schema connects papers, benchmarks, metrics, methods, method configurations, reporting groups, comparison scopes, source evidence, observations, semantic decisions and reuse state. Observations preserve raw decimals/units, normalization factors, printed precision, source-result identities, conflicts and synthetic provenance. Reporting in the same table does not prove experimental comparability.

RocksDB stores durable entities, metadata postings, ordered values, covering records and generation-bound reuse entries. FAISS supplies Flat, HNSW and IVFFlat search. The project implements the optimizer and operators; it does not rely on a pre-existing SQL optimizer to choose its plans. SQLite/NumPy/decimal references independently check physical answers over the frozen records.

The planner has twelve named families: scope/posting/ordered/covering numerical access; exact subset-first/global-first search; HNSW and IVF; metadata-first/score-first semantic semijoins; materialized aggregates; and complete numerical query caches. Analytical extensions support thresholds, intervals, exact pages and two-operand arithmetic. Three source composition shapes add column scans, row probes and rank-then-project joins, using unchanged native operators.

Eligibility precedes cost. Exact requests exclude unverified ANN routes. Exhaustive unquantized IVF is exact only under checked selector/probe conditions. Missing/ambiguous source cells are not zeros or silently averaged. Versioned cache entries cannot cross incompatible generations/policies. Unknown semantic decisions remain unknown.

Nonnegative fitted work models use metadata cardinalities, rank-block selectivity, result demand, physical work and maintenance costs. Composition has separate measured join/projection overhead. Planning itself is timed. Models bind to code, data, workload and relevant index/ANN files. No routing quotas, random rotation, fake delays or winner lookup tables are used.

## Data and inference

- 100 pinned, hash-verified PDFs, all processed with Docling;18,153 actual text chunks embedded at 2,560 dimensions with Voyager Qwen3 embedding4B.
- 1,720 automatically interpreted numerical observations from 51 papers / 349 source groups. This subset is smaller than the collected corpus. Source-word geometry recovers selected difficult development layouts while preserving provenance and unresolved units.
- Controlled and source-shaped connected50K mock-observation tracks, nested scales, fresh seeds and genuine configuration embeddings. Purposeful correlation/selectivity regimes reveal crossovers; they are fictional experiments, not additional real papers.
- 568 automatic configuration method links under the published decomposed-control policy: 35 true, 13 false, 520 unknown. That policy does not support arbitrary semantic predicates.
- Source references for21 tables (20 frozen selected plus one auxiliary),210 numerical values,40 categorical cells,12 figures and 60 questions. These are Codex source annotations, not independent human gold.

Voyager supplies actual inference. The production table translator uses `qwen35-397b-a17b`; the frozen text RAG baseline uses `qwen36-35b-a3b`. Larger models do not remove missing evidence or intent errors. Qwen3-VL32B, Gemma4-31B and pinned local DePlot are evaluated chart adapters. ChartQA provides a separate six-question auxiliary comparison. AxCell inspired result/cell provenance concepts; its full runtime was not reproduced. Original diagrams have bounded descriptions, not trusted numerical facts. OpenRouter was optional and is not credited for Voyager results.

## Measured planner results

Each study froze workloads/settings before evaluation. Timings are local warm measurements with declared planning, hydration and maintenance boundaries, not cold-disk or distributed performance. Exact execution agreement does not validate source extraction or scientific relevance.

| Study | Evaluation | Main result and limitation |
| --- | --- | --- |
| Numerical/hybrid |1,276 held-out requests;72,519 checked executions across the full study |At 50K, best-fixed/planner totals: controlled numerical3.73×, hybrid1.87×; source-shaped numerical2.67×, hybrid4.54×. Simple rule wins source-shaped cases; small-data planning losses remain. |
| Authored-text vector |288 held-out requests;18,720 checked executions across the full study |Real-paper exactk5 routes P05:24/P06:8/P08-all:8. Planner total45.57ms versus87.86ms fixed. Exhaustive IVF underselected; a 90%-calibration-mean contract still has an 80%-recall held-out request. |
| Numerical reuse |154 held-out queries in four entry states;47,960 lifecycle checks |Real P11/P12 choices and generation rejection work. Always-warm fixed P12 can win; build costs often fail to amortize for cheap extrema. |
| Analytical extension |192 held-out requests;1,892 SQL/decimal checks and4,608 timed path executions |All choices within10% of fastest execution. Controlled planner total about1.53× faster than fixed P04; planning reverses benefit on smaller/source-shaped strata. |
| Source composition |24 development queries,168 runs |All shapes agree; live generic questions select C03 and C01. Calibration only, no general composition speedup claim. |

![Measured numerical/hybrid scaling](results/figures/planner-scaling-v1.png)

Read the [route audit](results/routing-audit-v1.md) and individual [numerical](results/planner-evaluation-v1.md), [vector](results/vector-evaluation-v1.md), [reuse](results/reuse-evaluation-v1.md), [analytical](results/analytical-evaluation-v1.md) and [composition](results/source-table-composition-v1.md) reports for distributions, estimation errors, construction costs and losing cases. Different conditions can favor different routes; identical requests are not made to alternate artificially.

## Final source-quality results

The final 40-question paired QA run recovered 15/40 requested targets with text-only RAG and 13/40 with structured dispatch. Both include6/6 safe refusal decisions; answerable-target recovery is 9/34 and 7/34. Numerical tables missing from text, incomplete structured coverage and semantic attribution errors dominate. The structured dispatcher does not beat text RAG and loses two otherwise answerable cases by refusing too early. One prediction failed validation and remains failed.

Only one final question reached a typed source-table execution. Fixed/simple/cost alternatives agreed numerically but all failed its requested semantic evidence requirement. That case establishes no end-to-end latency improvement. A post-evaluation production guard prevents method-evidence requests from being silently replaced by numerical projection; it has regression coverage, not fresh held-out accuracy evidence.

On eight identical original scientific figures, selected-value QA is Qwen 3/8, Gemma 4/8, DePlot 2/8; complete-question results are 1/8,3/8,2/8. Failures include truncated tables, wrong axes/series/endpoints, lost panel identities and downstream selection of the wrong annotation despite correct transcription. Offline chart evaluation does not establish arbitrary live chart querying.

The [QA report](results/source-qa-final-v1.md) and [chart report](results/scientific-chart-final-v1.md) separate target recovery from complete support, citation validity, source interpretation and execution. References are not supplied to inference. These small curated sets are descriptive and Codex-reviewed; they cannot establish independent human accuracy or a broad research-population estimate. No failed outputs were removed to improve results.

## Delivery and limits

All current runtime models activate against their bound artifacts. An isolated offline rebuild recreated automatic and 50K mock RocksDB stores plus the full Flat/metadata index, passed 24 native answer checks and three neighbor comparisons, and checked source composition. This is a fresh physical rebuild from saved inputs, not fresh inference/extraction or a repeat of every frozen timing study.

Use the [five-minute demo](demo.md), [replay/rebuild guide](replay-and-rebuild.md), [applicability matrix](method-applicability.md) and `delivery-manifest.json`. Large data and caches remain local/ignored; a code-only checkout requires restoring or reconstructing them. Private credentials are excluded. Fresh language requests require Voyager; saved-result verification and physical rebuild do not.

Unsupported features include arbitrary SQL/Boolean joins, arbitrary semantic-property ranking, cross-paper scientific equivalence, bounded hybrid aggregation, whole-query semantic/hybrid caching and general chart answering. Extraction completeness and unresolved source scales remain explicit. The strongest demonstrated contribution is database planning and transparent measurement, with a useful bounded evidence explorer and a measured account of where source understanding fails.
