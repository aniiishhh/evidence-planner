# Routing diversity audit: frozen evaluation v1

These are the original held-out timings, grouped by query family and template. No workloads, coefficients or winners were changed for this audit. Identical input and unchanged resource state should select the same plan; workload variation should create justified crossovers.

| Track, 50K observations | Family | Chosen routes | Measured fastest | Within 10% |
| --- | --- | --- | --- | --- |
| controlled | numerical | P02: 47, P04: 38 | P02: 45, P03: 1, P04: 39 | 83/85 |
| controlled | hybrid | P09:index_nested_loop: 46, P10:index_nested_loop: 14 | P09:index_nested_loop: 46, P10:index_nested_loop: 14 | 60/60 |
| source_shaped | numerical | P02: 36, P04: 66 | P02: 36, P04: 66 | 102/102 |
| source_shaped | hybrid | P09:index_nested_loop: 50, P10:index_nested_loop: 22 | P09:index_nested_loop: 50, P10:index_nested_loop: 22 | 72/72 |

P02 is metadata-posting-first; P04 is a covering numerical order. P09 starts with metadata and a semantic semijoin; P10 starts with numerical order and a semantic semijoin. Join implementations remain candidates even when they lose.

The source-shaped hybrid total selects P09 for 50/72 requests (69%). All 36 configuration point lookups favor P09. Within the same modality+agent ranking template, P10 wins 22/36 and P09 wins 14/36. Controlled hybrid ranking also crosses over: P09 wins 16/30 and P10 wins 14/30. This is real query-dependent routing, not alternation for display.

P01 scans, non-covering P03, and hash semijoins often lose here. Their losses remain evidence; we do not inflate their selection shares. A family/template with one measured winner is legitimate. The numerical planner has misses, including one P03 aggregate winner; cost errors and every scale/template distribution are in the JSON.

The next vector study freezes external query text, metadata selectivity and quality contracts before measuring. It must report P05 subset-flat, P06 global-flat expansion, P07 HNSW and P08 IVF variants separately, including recall failures and cost error. Nearest-vector recall is distinct from semantic relevance. No method is promised a winning share.
