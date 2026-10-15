# Implementation checkpoint

Updated October 15, 2026. The project goal remains active. The planner, corpus text index and visual teaching dashboard execute; final source-quality and held-out evaluation work remains.

## Working components

- Python 3.12 environment and lockfile. Actual RocksDB, FAISS, Docling, PyMuPDF and pinned DePlot run locally. Voyager language, vision and embedding calls work; credentials remain server-side and out of Git.
- Canonical engine-v2 contracts preserve raw/normalized units, exact conversion factors, printed precision, conflict groups and source-result identity. Source reporting groups remain separate from verified comparison scopes. Legacy generations are preserved and rejected by current Store readers.
- One typed `UnifiedPlanner` enumerates numerical, semantic and hybrid alternatives. Its registry describes P01–P12. Validity and exactness restrict candidates before calibrated cost selection. Missing vector calibration has an explicit exact fallback.
- Numerical P01–P04 execute scope scan, posting/fetch, ordered score scan and covering score scan over RocksDB. Operator counters, measured nonnegative cost fitting, rank-block selectivity estimates and a bounded adaptive fallback are implemented.
- P11/P12 implement generation/policy-bound materialized aggregates and complete-query caches. Population costs and repeat-query amortization are measured separately. The planner considers them only when the matching entry exists.
- FAISS P05/P06 provide exact subset-first/global-first access. P07 is approximate HNSW. P08 supports partial-probe approximate IVF and a certifiably exact variant: unquantized `IndexIVFFlat`, inner-product metric, all lists probed, `max_codes=0`, exact selector. Tie resolution is deterministic. ANN quality calibration is tied to the precise core index; empirical mean recall is never a per-query guarantee.
- Actual vector metadata postings, covering metadata and full text records live in a generation-bound RocksDB index. Filter-first paths read postings first; vector-first paths fetch candidate metadata as needed. Read-only handles support concurrent readers.
- Hybrid P09/P10 join numerical observations to immutable configuration-level semantic decisions, using index nested loops or hash semijoins. Distinct configurations, unknown labels and frozen policy provenance are explicit. Local replay costs do not stand in for live LLM latency.
- All 100 pinned PDFs are collected, hash-verified and converted by Docling: 916 tables, 835 pictures, 1,751 crops, 46,123 raw text elements and 24,891 raw numeric candidates. These are processing counts, not validated measurement counts.
- All 100 papers now have actual Voyager embeddings: **18,153 text chunks, 2,560 dimensions, `qwen3-embedding-4b`**. Resumable bounded batches, checksummed caches, singleflight/generation locks, memmap assembly and atomic publication support restartability. `artifacts/semantic-corpus.json` identifies the generation.
- Automatic table repair/linking currently yields **32 accepted numerical observations from four source reporting groups**. The separate source-audited fixture has 39 claims. Full text coverage does not imply full structured-result coverage.
- Text RAG with checked citation IDs, a deterministic explicit-query grammar, and validated richer language proposals execute. Arbitrary natural-language accuracy remains unestablished.
- The default interface is now natural language: one question box, three visible examples, category browsing and an expandable example list. Advanced controls are collapsed. Bounded parsing and validated Voyager proposals produce typed requests; ambiguous numerical populations ask for a study, and unsupported capability ranking remains explicit. Answers appear before execution details.
- The **visual teaching dashboard** at `http://127.0.0.1:8765/` runs actual queries across all three types. It shows operator pipelines, predictions versus measured times, work counters, score-rank histograms, source text/crops and JSON diagnostics. Mock, fixture and automatic generations are identified separately. Question embedding occurs only on explicit search; unchanged questions reuse their vector.
- 31 pytest tests pass. Browser checks cover live numerical/semantic/hybrid queries, plan crossovers, source-crop loading, aggregate/empty/error states, keyboard tabs, reduced motion and 390-pixel mobile layout without horizontal overflow. The built wheel includes all web assets.

## Measured development results

Numerical: 40 equally weighted controlled queries, five repetitions, separate calibration/development seeds. Including planning, total latency is **42.3 ms**, versus **94.3 ms** for the strongest fixed applicable numerical path. Planning totals about 1.83 ms. Choices: P02 twelve times, P04 twenty-eight times. This is a warm local crossover demonstration, not a universal or final held-out claim.

Hybrid: P09 sixteen/P10 fourteen choices over 30 development cases. Both join implementations and orderings agree with independent expected results. The synthetic labels are generator truth.

Full-corpus vector operator evaluation: 64 query/subset combinations on the real 18,153-chunk index. Exact P05/P06 outputs and exhaustive P08 outputs agree. The development P05/P06 selector chooses P05 48/P06 16 times; the live common planner additionally considers exhaustive P08. ANN low-breadth failures and all recall results are retained in `artifacts/vector-corpus-benchmark.json` and the durable JSON summary. Corpus-vector queries are operator probes, not independent semantic-relevance labels. The current ANN regression/quality estimates use development cases and must not be presented as final held-out results.

Live browser demonstrations show P02/P04 numerical and P09/P10 hybrid crossovers, plus exact exhaustive IVF for a selective paper filter. One unrestricted approximate browser query recovered only 60% of exact neighbors; this is displayed as a failure case, not removed.

ChartQA comparison: six curated questions, identical downstream reasoning, Qwen vision 3/6, Gemma vision 1/6, DePlot 0/6. This sample does not establish general model rankings. Scientific chart outputs remain approximate/unverified. The pinned DePlot revision is recorded.

Live source predicate decisions: SteP=true, Agent-E=true with checked literal source quotes; AgentOccam=unknown. Reporting-paper architecture is never inherited by every baseline in its tables.

## Remaining work

Expand contextual table/method/result linking across the 100-paper corpus. Audit the mock schema and distributions against source patterns. Finish corpus chart/diagram quality inventories and bounded source-QA evaluation. Freeze final query-template and parameter splits before tuning against them, then calibrate and evaluate all selectors with distinct calibration/held-out samples and explicit cold/warm regimes. Improve estimates where observed misses justify it. Consolidate clean rebuild commands and the final report. Human review remains optional and non-blocking.
