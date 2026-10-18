> Current revamp: read [implementation status](implementation-status.md) and [current report](final-report.md). The older families/checklist below describe historical studies, not complete active-pilot QA or expansion readiness.

# Implemented methods and applicability

The optimizer enumerates valid physical alternatives before comparing estimated milliseconds. Query meaning, source scope, exactness and available state determine eligibility; no method is required to win. `PlannerFacade` preserves the completed legacy planner and delegates analytical operations to their separately evaluated variants.

| Family | Implemented access path | Eligible queries | Required conditions and limits |
| --- | --- | --- | --- |
| P01 | RocksDB full scope scan and observation fetches | Numerical top-k and count/sum/mean/min/max; analytical ranges, bounded operations and differences | One declared source group or verified comparison scope. Exact over stored claims; source correctness is separate. |
| P02 | Selective metadata postings, complete-row fetches and filtering | Same numerical/analytical contracts as P01; point/operand unions for differences | All residual conditions are checked after candidate access. A selective posting is not itself a proof that other conditions hold. |
| P03 | Ordered RocksDB value index, then row fetches | Legacy numerical top-k and min/max; separately implemented analytical range/bounded aggregate/difference variants | Early stop only when the operation's demand is satisfied. Analytical variants seek to a value boundary; sum/mean/count still consume the qualifying interval. |
| P04 | Ordered covering RocksDB index | Same operation eligibility as P03 | Cover payload contains fields needed for filters/ranking. Source/configuration evidence is read separately after execution. |
| P05 | Metadata filter, exact FAISS Flat subset construction/search | Exact nearest-vector top-k; also an eligible exact route under an approximate contract | Includes subset-build, metadata and distance work. Live semantic interface returns chunks; standalone mock-vector experiments use configuration descriptions. |
| P06 | Exact global FAISS prefixes, metadata filtering, repeated expansion | Same vector contracts as P05 | Stable tie/boundary logic proves completion. Every repeated global vector pass is charged; a short unverified prefix is insufficient. |
| P07 | FAISS HNSW plus candidate expansion/post-filtering | Explicit approximate nearest-vector contract | Excluded from exact requests. Calibration mean recall is index-bound and does not guarantee this question's recall or source relevance. |
| P08 | FAISS IVFFlat, ID selector and probe choices | Partial probing under an approximate contract; exhaustive unquantized search under checked exact conditions | Exact eligibility requires unquantized IVFFlat, inner product, all lists, no `max_codes` cap and an exact selector. Include mapping/filter/probe work and build/load costs. |
| P09 | Metadata-first configuration semijoin, then numerical ranking | Top-k with a named frozen semantic policy | Configuration decisions can be true/false/unknown. Unknown is excluded explicitly. Index nested loops and hash semijoin are both implemented and costed. |
| P10 | Numerical-order access, configuration semijoin and safe stop | Same hybrid top-k contract as P09 | Stop after enough qualifying observations/configurations. Duplicate configurations use their best qualifying value when distinct output is requested. |
| P11 | Generation/policy-bound materialized count/sum/min/max witnesses | Legacy numerical aggregates, with mean from sum/count; checked disjoint complete roll-ups | Matching complete entry must exist. Construction and maintenance are charged separately; residual filters or incomplete/overlapping partitions cannot borrow the entry. |
| P12 | Generation/full-query-bound complete-result cache | An identical completed legacy numerical query | Matching entry must exist and remain valid; selection can still prefer an index. Cache population is not free and is included in request/lifecycle reporting. |

All four analytical paths implement the same interval openness, metadata/conflict policy, deterministic tie order and cursor semantics. Differences require two explicit claims or explicitly aggregated operand sets within one metric/scope. Repeated-run configurations without an explicit aggregate refuse ambiguity. Percentage-point and relative-percent differences are distinct. Code performs arithmetic; an LLM never supplies a result value to these operators.

## Unsupported combinations

- Whole-query semantic/hybrid result caching is not implemented by P12. Frozen per-configuration semantic decisions are a different reuse mechanism.
- P11/P12 do not cover analytical bounds, cursors or two-operand arithmetic. These queries never enter legacy reuse eligibility.
- Value-bounded hybrid ranking, hybrid aggregation, arbitrary Boolean expressions/negation, cross-scope differences and multi-metric utility ranking are not implemented. The language front end must clarify/refuse, not drop the condition.
- General SQL joins and arbitrary natural-language accuracy are not claimed. The implemented joins connect configuration identities, source observations and predicate decisions under explicit contracts.
- Scientific equivalence across papers is not inferred from a shared benchmark name. Automatic source groups remain source-local; deliberately verified mock comparison scopes support controlled crossovers.
- No cold physical-disk latency or distributed execution claim is made. Payload-byte counters are not physical I/O measurements.

## Research tools and references

| Tool/reference | Actual role | Limit |
| --- | --- | --- |
| RocksDB | Persistent entities, metadata postings, ordered/covering indexes, statistics, predicates and reuse entries | The optimizer/operators are implemented in this project; RocksDB does not supply the relational query planner. |
| FAISS | Exact Flat, HNSW, IVFFlat and filtered semantic access; method-evidence retrieval | Vector similarity/recall is not semantic or scientific truth. |
| SQLite | Independent membership, ordering, aggregation and semijoin execution references | An oracle over the same records cannot validate extraction or model labels. |
| Docling | Converted all 100 PDFs, table/text/layout extraction and source regions | Detection/conversion counts are not numerical source accuracy. |
| PyMuPDF | Original PDF words, geometry, page/crop rendering and source verification | Geometry and literal words still need correct semantic roles and units. |
| Voyager | Actual text/vision/embedding requests, source-role interpretation, predicates and language front end | Cached local inference replay is reported separately from live inference. Model interpretation is not independent human annotation. |
| DePlot | Pinned local chart-to-table development baseline | Executed on the bounded ChartQA comparison and four development/eight final scientific figures; not a generally accurate scientific-chart extractor. |
| ChartQA | Six pinned auxiliary development images/questions with official reference labels | Small curated auxiliary sample; not the final scientific-paper chart evaluation. |
| AxCell | Adopted result identity, cell role and evidence/provenance concepts in the canonical schema | Full AxCell runtime was conditional and is not implemented or reported as a reproduced baseline. |
| ACORN | Research guidance for filtered vector selectivity/correlation and applicability experiments | Full ACORN algorithm is not reproduced. |
| Text-only RAG | Implemented same-corpus text retrieval/answer baseline | Final paired source-QA evaluated:15/40 requested targets; structured dispatch13/40, with failures preserved. |
| OpenRouter | Optional configured fallback capability | No project result should imply it was used when the actual call was Voyager. |

Completed evidence: [numerical/hybrid](results/planner-evaluation-v1.md), [vector](results/vector-evaluation-v1.md), [reuse](results/reuse-evaluation-v1.md), [analytical](results/analytical-evaluation-v1.md), and [routing audit](results/routing-audit-v1.md). Final [source QA](results/source-qa-final-v1.md) and [scientific charts](results/scientific-chart-final-v1.md) retain negative results. [Source composition](results/source-table-composition-v1.md) adds C01/C02/C03 projection/join shapes and generic paper-level language; its overhead model is development-calibrated, not a new universal speedup claim.
