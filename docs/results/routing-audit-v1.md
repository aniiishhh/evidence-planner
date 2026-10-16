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

The completed [vector study](vector-evaluation-v1.md) adds P05 subset-flat, P06 global-flat, P07 HNSW and P08 IVF. Across 40 nonempty real-paper exact k=5 cases, chosen routes are P05:24/P06:8/P08-all:8, while measured fastest routes are P05:6/P06:8/P08-all:26. The model underselects exhaustive IVF; this is an estimation gap rather than missing workload diversity. Approximate contracts exercise HNSW and partial IVF with their recall losses retained. Nearest-vector recall is distinct from semantic relevance.

The [reuse study](reuse-evaluation-v1.md) varies entry state for identical numerical queries. At 50K with both reuse types ready, controlled choices are P04:10/P11:19/P12:6 and source-shaped choices are P04:17/P11:9/P12:16. A live query switches P02 to P12 on an identical repeat, while a cheap ordered query can bypass its cache. All 42 cold source-shaped requests select P04; that concentrated regime is retained because the alternative timings support it, and is not presented as a routing benefit. An always-warm fixed cache can also beat planner totals.

Ongoing routing checks compare chosen and measured-fastest distributions within query family, template, scale, quality contract and cache/resource state. Investigate excessive concentration when other methods are measurably better, improve statistics/costs on calibration data, and require a freshly frozen confirmation workload before claiming the repair generalizes. Purposeful crossover scenarios are separate from representative workloads. No per-method quota, forced rotation or random selection is used; identical inputs and unchanged relevant state should remain deterministic.
