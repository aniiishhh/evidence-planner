# Source table composition and paper-level questions

The source query layer joins literal configuration fields across columns/tables within one paper. Users can ask **“What is the best success rate reported in the WebArena paper?”** or **“Which website is Agent-E least successful on?”** without knowing a table number. Source location, metric, conditions and configuration names are resolved from metadata; numeric values enter only during database execution. A named reference remains an optional constraint.

Three physical shapes use the existing, unchanged P01–P04 operators:

| Shape | Work | Useful condition |
| --- | --- | --- |
| C01 | Scan projected columns, join literal rows | Broad projection or column ranking |
| C02 | Probe configuration postings for named rows | Selective configuration lookup |
| C03 | Rank one column, then fetch projected cells for winners | Small result limit with several projected columns |

The optimizer compares native access cost plus separately measured projection/join overhead. It never rotates routes to create variety. A bounded development calibration selected the first eight metadata-sorted multi-column development tables: 24 queries, three repetitions, 168 physical runs. All applicable shapes agreed; no case was rejected. This fits composition overhead only and establishes neither held-out source accuracy nor a new speedup. Runtime verifies canonical generation, native coefficients, physical code, workload and sample hashes. Missing calibration uses an explicitly uncalibrated exact fallback.

Seven focused tests cover independent SQLite membership/order/ties, all three shapes, native P01–P04 alternatives, literal continued-table joins, missing and ambiguous cells, units, exact rational differences, generation/query rejection, measured cost fitting and paper-level language/schema handling.

Live generic probes selected C03 for WebArena's best machine configuration (GPT-4, CoT yes, UA hint no, printed14.41), and C01 for Agent-E's lowest website result (Booking, printed27.3). These are demonstrations, not held-out latency measurements. A WebVoyager human-evaluator question still clarified unnecessarily; it is retained as a translation failure. Typed execution independently returns the correct 19 percentage-point difference.

The translator uses Voyager `qwen35-397b-a17b`, temperature0, reasoning disabled and native structured output. Operation-specific schemas enforce rank/difference field invariants. Machine-agent population is separate from human/automatic evaluator identity. Catalog inputs expose row/column identities and memberships, captions and units, with no measured values or answer references. A larger model does not guarantee correct intent; final source-QA records its failures.

Exactness applies to stored claims. Source completeness remains unknown. Stars, model versions and printed conditions remain distinct. No cross-paper row-identity inference or experimental equivalence is introduced. Semantic predicates and unsupported bounds/aggregates cannot be silently removed; analytical requests delegate to the existing bounded engine. Some paper-level questions remain ambiguous or unsupported.

Raw calibration: `artifacts/source-table-calibration-v1/{workloads,samples,model}.json`. It resumes a compatible completed calibration rather than collecting it again.
