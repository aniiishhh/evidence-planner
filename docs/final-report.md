# Evidence Planner: final project report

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
