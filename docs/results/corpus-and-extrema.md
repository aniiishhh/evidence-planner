# Corpus measurements and ordered extremum proofs

October 15, 2026. Working implementation checkpoint; the full project remains active.

The verified automatic corpus publication now contains 1,357 observations from 47 papers, in 246 source reporting groups. Its table-role stage attempted 438 selected tables across all 100 papers, accepting 1,050 success, 166 accuracy, 58 source-score, 44 latency, 26 action-count and 13 token-count measurements. Selection used source captions and numeric cells, never reference answers. The original raw extraction contains 916 tables.

Values, method labels and contexts are recovered from exact source cells using model-proposed roles. Printed precision, units, uncertainty, footnotes and source coordinates remain attached. These checks do not establish independent source accuracy or complete extraction recall. Source reporting groups are not verified experimental comparison scopes.

## Verification and publication

Every published source group passed independent SQLite ordering and aggregate checks against applicable RocksDB paths: 12,700 checks in total. One selected table (`2210.03945v2`, extraction table index 8) failed the bounded-input limit. Other rejected cells/tables retain explicit reasons, including unresolved roles, units and geometry. No failed output was silently repaired or counted as an accepted measurement.

The initial publication attempt encountered execution-code drift during the long inference stage and published no partial index. Replay reused cached model responses, then completed verification under one code version. Publication now records verification-code hashes and an immutable snapshot, checks those hashes before verification, and distinguishes completed role processing from verified publication. No new inference is needed merely to replay the accepted role results.

Authoritative local artifacts:

- `artifacts/automatic-corpus.json`: published generation and counts.
- `artifacts/table-linking-corpus.json`: role-stage outcomes and publication status.
- `data/indexes/automatic-corpus-9826002d259265a5`: immutable numeric RocksDB index.
- `data/generated/automatic-corpus-9826002d259265a5.json`: generated records and related entities.

The live server prefers this publication and falls back to the automatic pilot only if the corpus descriptor is absent. Catalog groups include source paper, header, context axes and source page. Identical headers on different pages are distinguishable without guessing printed table numbers. If needed, an explicitly labeled source-region index distinguishes extracted grids on the same page.

## MIN/MAX as ordered database queries

P03 and P04 can establish a minimum/maximum from the first qualifying row of a complete correctly ordered index. The function, rather than an unrelated top-k direction or limit, determines index direction and row demand. COUNT/SUM/MEAN still require complete population coverage; P03 refuses these functions. Cardinality and cost estimation use the same ordered requirement as execution.

Scalar extrema retain a deterministic witness ID separate from ordinary result IDs. The API hydrates that source record and crop. Materialized summaries and result caches preserve the witness and explain their generation-bound coverage argument; older cache entries without witnesses remain readable without invented provenance.

Live checks:

| Question | Answer over the source-local fixture | Ordered work |
| --- | --- | --- |
| Maximum success rate in the WebArena paper | 14.41 percent, one source witness | P03/P04 each read one row; P01/P02 each scan seven. |
| Minimum success rate in the Agent-E paper | 44.3 percent, one source witness | P03/P04 each read one row; P01/P02 each scan five. |
| Maximum success in the selected `2305.11854v4` source group | 45 percent, one automatic source witness | All four paths agree; crop endpoint returns the original PNG. |

These answers describe the stored subsets, not all possible reported results in each paper. One cold live WebArena request selected P04 but P03 ran faster; the dashboard retains that cost-model miss and explains the cache-order limitation of sequential alternative timings. Row-count proofs do not imply a universal latency improvement.

## Simple questions, detailed execution

The default interface keeps one natural-language question, exactly three example questions, category browsing and an expandable additional list. Advanced dropdowns remain collapsed. Answers precede operator pipelines, coverage proofs, estimates versus observed times, actual work, source evidence and typed diagnostics. MIN/MAX examples now exercise the real planner rather than a canned answer.

Explicit paper IDs, full titles and distinctive title prefixes constrain corpus queries. A selected scope supplies only that scope to the language model; a named paper supplies only its groups, with a 24-group prompt bound. Missing populations produce a study clarification. No arbitrary truncated scope list becomes an implicit default. Numerical model proposals cannot silently switch to another named paper.

Verification passed: 49 pytest tests, Ruff and JavaScript syntax checks. Browser checks cover the live maximum with source witness, exactly three examples, collapsed advanced controls and a 390-pixel viewport with no horizontal overflow. Live semantic search selected P06 and agreed with exact subset and exhaustive-IVF references; the scoped Voyager language fallback returned a three-choice source clarification. The rare-bottom hybrid selected P09 and agreed with both join implementations and orderings.

This remains development functionality evidence. Final held-out query templates, independent source QA/relevance, realistic mock embeddings and broader chart/diagram evaluation are unfinished.
