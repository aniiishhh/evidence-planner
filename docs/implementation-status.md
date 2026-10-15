# Implementation checkpoint

Updated October 15, 2026. Implementation is underway; the project goal remains active. Git is initialized and commits preserve major milestones.

## Working components

- Python 3.12 environment and lockfile; Docling, PyMuPDF, RocksDict, NumPy, FAISS, PyTorch and Transformers import and execute locally on the 24 GiB Apple Silicon machine. Four threads are used for Docling/FAISS/DePlot work.
- Live Voyager schema, image and 2,560-dimensional embedding requests succeeded. The adapter caches credential-free requests/responses, rejects incomplete language output and records replay separately from inference latency.
- Explicit query contracts and verified-scope guards. Source reporting groups remain separate from experimental comparison scopes. Raw/normalized units, exact Decimal conversion factors, printed precision, source conflict groups and result-identity status are now validated in engine-v2. Legacy generations are preserved and new versions use separate paths.
- Actual RocksDB numerical scan, posting/fetch, ordered score scan and covering scan paths. Each has actual work counters; keys preserve numerical order and deterministic ties, including negative/zero values and unusual identifiers.
- Measured nonnegative operator-cost fitting, rank-block correlation statistics, valid numerical candidate enumeration and EXPLAIN output. Controlled adaptive fallback preserves visited work and answers.
- FAISS exact subset/global paths and HNSW/IVF experiments, with stable chunk IDs, generation manifests, explicit exact/approximate modes and measured ANN recall.
- Semantic-first/score-first configuration joins, distinct configuration ranking, index nested loops/hash semijoins and immutable predicate-policy caches. Synthetic replay is labeled generator truth and excludes live inference costs.
- Versioned materialized summaries and full-query caches, with generation/query-policy keys, population costs, repeat-query timings and empirical amortization. Narrow queries can require many repeated lookups to amortize materialization; population costs and those outcomes are retained.
- Docling conversion of all five pilot PDFs: 41 tables, 51 pictures, 92 crops, 1,760 raw numeric candidates and 982 genuinely embedded text chunks. Crops were generated without reported coordinate failures; selected source crops were visually inspected.
- Conservative automatic table repair and cell-role linking. A separate automatic database contains 32 accepted observations from four source reporting groups at this checkpoint. Records carry model interpretation provenance; problematic tables/units remain rejected or unresolved. Original reference answers were not extraction inputs.
- Text-only RAG baseline with checked citation IDs; a bounded literal query parser; richer language proposals are validated against explicit scope/metric/direction/limit constraints. Arbitrary natural-language accuracy is not established.
- Local read-only API for live planner/executor runs, actual evidence hydration and source crops. A browser frontend awaits the requested design preference; backend work continues independently.
- 100 version-pinned accessible PDFs collected across WebArena, WebVoyager, VisualWebArena and MiniWoB-related papers. All 100 PDFs completed Docling conversion: 916 tables, 835 pictures, 1,751 crops, 46,123 text elements and 24,891 raw numeric candidates. These counts do not establish extraction accuracy. Restartable status is in `artifacts/extraction-corpus.json`.

## Measured development results

The latest numerical development run evaluates 40 equally weighted controlled queries with five repetitions, after fitting on a different seed. Including planning, total latency is about **42.3 ms**, versus **94.3 ms** for the strongest fixed applicable numerical path. The simple rule baseline takes about **47.2 ms** of execution; its selection overhead is not included. Planning accounts for about **1.83 ms** across the 40 queries. The cost planner chooses P02 twelve times and P04 twenty-eight times. These are warm local measurements, not disk-I/O scalability or final held-out claims.

The hybrid development selector chooses P09 sixteen times and P10 fourteen times over thirty test queries. Both join implementations and orderings agree with independently implemented expected results. The real-embedding operator test covers sixty-four query/subset combinations, with both exact paths agreeing; its preliminary selector uses both P05 and P06. ANN recall is separately reported and includes poor low-breadth cases.

The bounded six-question ChartQA validation comparison uses identical downstream reasoning: Qwen vision 3/6, Gemma vision 1/6, DePlot 0/6. This small curated sample is insufficient to rank models generally. Both scientific chart outputs are retained as approximate/unverified. These failures are reasons to preserve uncertainty and improve extraction, not reasons to block database implementation.

The uncorrected Docling audit finds the expected numerical token on the source page for 38/39 fixture observations. This is **token discovery only**, not full claim accuracy: correct method/header/unit linking remains a separate check.

## Remaining work

Finish full-corpus quality inventories, expand contextual linking and method evidence, index the broader corpus text, and consolidate clean rebuild/evaluation commands. Canonical normalization and paired conflict records are now implemented; further schema and statistical audits remain. Add a unified planner interface across numerical/vector/hybrid/reuse choices and measured cold/cached predicate costing. Freeze final workload/evaluation splits before tuning against them. Finish bounded chart/diagram evaluation, the evidence explorer, source-QA evaluation and the reproducible final report. The full M0–M9 scope is retained.

Manual source review can add a separate evidence stratum through small crop/answer packets when convenient; it is not an exit gate for continued implementation.
