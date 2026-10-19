# Evidence Planner revamp: papers to queryable evidence

Date: 2026-10-18. Status: **15 real papers and aligned capability mocks are published; the bounded M11 cost study is complete with weaknesses; M9 quality and M12 full reproduction/expansion readiness remain open.** Active `composite-units-v2` has 35,139 records and 3,256 vectors. Scope/typed row predicates are repaired; current QA runs and limitations are separate in [current status](implementation-status.md).

Work branch: `revamp/evidence-ingestion-pilot`, created directly from checkpoint `774f188` on `finish/mixed-evidence-answering`. That checkpoint preserves all previously uncommitted Git-eligible work. Ignored PDFs, caches, indexes and raw experiment artifacts remain in the shared workspace; a Git commit does not back them up.

This is the current forward plan. It supersedes the optional SQL/query-language proposal and the earlier ten-region pilot as the main implementation sequence in [the ingestion revision](evidence-ingestion-revision.md). Preserve those prepared inputs and historical results. The original [project proposal](../Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf) supplies the completeness-aware database goal; the user's subsequent decisions govern this revamp.

**Acceptance update:** aim for roughly 90% or better correct, useful pilot answers; explicitly document remaining edge failures. This is the user’s clarified target, not a measured result. Avoid repeated retries on one edge case.

**Compiler follow-up after assessment:** executable conditions, parallel independent translations, exact program normalization and verified source-family expansion are implemented. A selected follow-up improves eight previously assessed complete outcomes versus four earlier, but cross-paper/SteP-list and evidence gaps remain; no new whole-pilot percentage. [Results](results/compiler-followup-v1.json). Work stops before part 7.

**Current scoped work:** [finish checklist](finish-checklist.md) part 6 is assessed; stopped before part 7. Latest pilot strict success is 17/26 versus text RAG 7/26; four fresh prompts yield 2/4 for each. The 90% answer-quality target is not met. Executable machine-only population restrictions and compiler/decomposition brittleness remain priorities before packaging. [Part 6 assessment](results/finish-part6-v1.json). The preceding part 5 study is complete: A refreshed nonnegative latency regression accounts for shared planning work, metadata/cardinality, payloads and result assembly. A bounded calibration/tuning/test run chose routes within 20% of fastest on 19/20 probes across real/1K/50K databases. Five routes were selected naturally, with explicit prediction outliers, one 1K hybrid route loss, and cases where planning outweighs savings. See [the part 5 checkpoint](results/finish-part5-v1.json). This is planner performance, not answer accuracy. Earlier milestone notes below remain historical.

## Model decision and proposed priorities — October 18

Planning update only; no further implementation or QA rerun starts here. Keep `deepseek/deepseek-v4.1-flash-1017:nitro` through the existing DeepInfra route as the default. Haiku, Step and Luna trials remain separate experiments; the Luna wire adapter does not replace the application schema. The model trials did not establish an overall accuracy improvement.

1. **Correct evidence and query populations first (pasted issues 1–2).** Retrieve the specific table sections, continuations, footnotes and explanatory passages; resolve the requested rows, conditions and arithmetic operands without relaxing validation. Distinguish candidate-catalog recall, final source selection and downstream evidence completeness. For broader catalogs, retain BM25 and consider semantic fallback plus coverage-driven expansion; a fixed 12/24 shortlist cannot establish an exhaustive population.
2. **Ownership and numerical meaning (issues 3–4).** Strengthen source-grounded configuration/property links, cumulative-ablation interpretation, header/condition attribution and supported units. Repair missing ingestion links where needed; do not rerun extraction when the necessary evidence is already stored. Unknown ownership stays unknown, and reporting-paper properties never transfer automatically to baseline rows.
3. **Question-time visual evidence (issue 5).** After retrieving a relevant chart, send a bounded high-resolution crop/panel with its caption, source passages and stored metadata to a verified vision-capable model. Keep DeepSeek as the main query model; choose a visual reader based on capability and the prior tests. Add image/panel support to answer validation rather than requiring a textual quote for a purely visual observation. Cache exact-input results, bound calls, cite panels, and distinguish approximate visual readings from stored exact values; database code still performs arithmetic. This stage is proposed, not implemented.
4. **Estimator and optimizer evidence (issue 7).** Preserve the existing physical routes; address measured materialization/setup errors and compare against fixed routes and a simple heuristic, including planning overhead. This remains a core CSE 510 deliverable and should be completed before corpus expansion, without artificial route quotas or defaulting to a new ML model.

Schema simplification supports priorities 1–2: first consider lossless definition/enum deduplication, then a compact typed wire format only if source IDs, allowed combinations and operation semantics remain checked by the original contracts and execution guards. It is not by itself a remedy for missing evidence or wrong attribution. Issue 6 is the failure evidence for these priorities, not a separate implementation task. Use bounded checks for each change, then one consolidated pilot assessment; defer the 100-paper rollout until pilot quality supports it.

## Outcome and boundaries

Build a reliable pilot over **12–15 existing research papers**, starting with useful source evidence rather than answer prose. Interpret tables, charts and other figures during ingestion; preserve the actual values, conditions and source anchors; retrieve the appropriate evidence; execute numerical and relational operations through our planner; then synthesize a readable, cited answer from that evidence. Answer synthesis now runs downstream of execution when requested by the API; the UI enables it by default.

The demonstration must show real RocksDB and FAISS use, useful questions of different difficulty, several justified physical choices, and measured estimated-versus-observed costs. Small real-paper queries demonstrate meaning and correctness. Aligned fictional datasets demonstrate scale and cost crossovers. Neither substitutes for the other.

Keep the working engines, instrumentation, provenance, immutable generations and dashboard. Update adapters, dispatch and operators where needed. **No new query language or SQL interface.** Natural language compiles to a validated internal typed query; that internal representation is an implementation contract, not a language the user must learn.

## Decisions carried forward

| Decision | Reason and implementation consequence |
| --- | --- |
| Start with 12–15 papers, rather than reprocess all 100 immediately | Diagnose actual ingestion failures and stabilize contracts before expensive expansion |
| Keep the browser/computer-agent domain and selectively fill evidence gaps | Shared terminology supports useful questions; shared benchmark names alone do not establish comparable experiments |
| Docling supplies structure; VLMs supply bounded interpretation | Preserve layout, cells, text, captions and crops; do not ask a model to invent a paper-wide database from memory |
| Qwen3.6-27B is the numerical/table candidate; Gemma4-31B is the chart-metadata candidate | The [numeric pilot](results/vlm-quick-v1.md) and [chart-metadata pilot](results/chart-metadata-v1.md) show different task strengths on small samples; these are candidate roles, not a general ranking |
| Use OpenRouter DeepSeek for the remaining pilot requests after the user’s speed instruction | Baseten returned429 on an image probe and two minimal text attempts. Explicit DeepInfra/fp8 served the requested DeepSeek v4.1 Flash1017:nitro with image/schema support. Preserve prior Qwen/Gemma outputs and source-only checks; this is a transport/model change, not an accuracy claim |
| Use a second model selectively | Retry failed, ambiguous or inconsistent regions; avoid doubling every ingestion call. Agreement is not proof |
| Cover diagrams and qualitative figures too | Store source-linked descriptions first; structured components/relationships only where supported and checked. No diagram capability has yet been established |
| RocksDB stores structured evidence and indexes; FAISS stores evidence-linked embeddings | Images/PDFs remain files referenced by records. A vector is a search representation, not authoritative numerical data |
| Preserve useful actual passages as well as rows and series | Captions alone cannot establish methodology, configuration or semantic properties |
| Accuracy of evidence and database execution comes before synthesis quality | A stronger answer model cannot recover missing or incorrectly attributed source evidence |
| Some unreadable charts are an acceptable documented limitation | Aim for over 90% correct, usable extraction across the evaluated pilot evidence. Report extraction coverage and correctness separately with explicit denominators; the current sample field checks do not establish this target |
| Align new mocks with the new schema | Both stores must describe the same fictional evidence; old description-only workloads remain historical |
| Retire obsolete paths as replacements become usable | Audit dependencies first, build fresh generations, then remove duplicate/default legacy flows; avoid carrying two confusing active applications |
| Route by eligibility and estimated cost | Curate informative workloads, but never add route quotas, random routing or question-ID-to-plan rules |
| Manual review is optional and lightweight | Proceed with explicit agent/source checks and automated execution references; never label these independent human gold |
| Keep the interface clean and educational | One NL box, three examples, optional example categories; detailed source and execution views after the answer |

## Target pipeline

```text
Pinned PDF
  → Docling layout/text/tables/pictures + PDF coordinates/crops
  → region classification and caption/local-context linking
  → bounded table/chart/figure interpretation
  → structural, source and attribution checks; unresolved items retained
  → versioned rows/series/passages/measurements and coverage records
  → RocksDB entities + postings + numerical indexes + statistics
    and FAISS passage/row/series/figure-description vectors

Natural-language question
  → scope/entity resolution and validated typed operation
  → eligible physical alternatives + cost/cardinality estimates
  → selected execution, fetches/joins/aggregation/arithmetic
  → source-linked evidence, completeness and uncertainty
  → evidence-grounded answer synthesis + actual execution trace (M8b)
```

Ingestion is question-independent. Evaluation answers and scoring references never enter extraction prompts, embeddings, semantic labels or query planning. Query interpretation may use bounded source metadata, but must not quietly drop conditions to obtain an executable query.

## Paper selection

The existing collection contains 100 pinned PDFs selected by relevance/accessibility around WebArena, WebVoyager, VisualWebArena and MiniWoB. It was not balanced by chart/table complexity. Use a source inventory to select the pilot; replace a candidate only for a recorded coverage/accessibility reason, before evaluating the new pipeline.

**M1 selection complete:** WebArena, SteP, AgentOccam, Agent-E, VisualWebArena, WebVoyager, BAGEL, AutoWebWorld, Plan-and-Act, WALT, Synapse, WebRouter, WebSight, ShowUI, and *Attacking Vision-Language Computer Agents via Pop-ups*. All 15 original candidates were retained after source/layout review; no new download was needed. See the [cohort report](revamp-pilot-cohort.md) for frozen versions, evidence coverage and limitations.

Required coverage across the cohort:

- Straightforward and complex tables: merged headers, footnotes, uncertainty, missing cells and multiple experimental conditions.
- Grouped bars and line charts, including multiple panels and at least one dual-axis/log-scale challenge if available.
- Architecture/pipeline diagrams and screenshots/qualitative examples, separated from numerical charts.
- Useful method passages and evidence split across text, tables and figures.
- Same-study comparisons and some genuinely compatible cross-paper cases; also incompatible cases that require qualification.
- Easy, typical and difficult layouts. Include known failure cases rather than selecting only successful extractions.

All pilot papers are development material at the project level because the collection has already been inspected. Reserve fresh regions/questions for confirmation and record their exposure; do not claim an untouched external paper benchmark. Inventory all regions, including skipped/unsupported ones, so successful examples cannot hide missing coverage.

## Migration and cleanup map

The branch is already created. This is a preliminary ownership/disposition map, **not a claim that the listed modules are unused**. During M2a, check actual imports, CLI/server entry points, scripts, tests, UI dependencies and generation descriptors before removing anything. Track each decision and its replacement in a small migration ledger alongside this plan.

| Existing part | Intended treatment |
| --- | --- |
| Original PDFs, Docling outputs, PDF words/grids, crops, source hashes | Keep as provenance and reusable inputs. Re-extract only where layout/cropping is inadequate |
| `provider.py`, `metadata_response.py`, response caches | Keep useful API/parsing/cache mechanisms; version extraction prompts/schemas. Reuse a cached response only when every relevant input/setting matches |
| `grounded_tables.py`, `grid_roles.py`, geometric/source anchoring helpers | Reuse valid mechanisms; simplify overlapping heuristics after measuring the VLM-assisted replacement |
| `models.py`, `storage.py`, `readonly_store.py`, `vector_metadata.py` | Extend/version contracts and indexes. Compatibility adapters are temporary and explicitly tested |
| `planner.py`, `executor.py`, `hybrid.py`, analytical/vector operators | Preserve useful physical implementations; adapt eligibility/statistics. Remove redundant or incorrect variants only after checking callers and correctness |
| Whole-table/picture units in `evidence_units.py`, old text chunk/index assembly | Replace the primary representation with contextual rows, series, figure descriptions and traceable passages; retain parent-region records where useful |
| `answering.py`, `evidence_retrieval.py`, `source_table_runtime.py`, `server.py` dispatch | Consolidate overlapping retrieval/answer paths behind the typed evidence dispatcher. Keep source support/citation safeguards. Retire old question-time-only extraction and answerer-bypass evaluation when replacements pass |
| Old FAISS files and RocksDB indexes (`data/indexes/` and artifact descriptors) | Build fresh real-pilot and mock generations. Archive the baseline; switch active descriptors atomically and verify the dashboard/API actually use the new generation |
| Old cost weights, semantic decisions, summaries and result caches | Treat as historical or generation-incompatible. Recompute/recalibrate for changed records/indexes; never inherit old performance/semantic activation silently |
| `datasets.py`, `realistic.py` and generator scripts | Retain seeded generation/integrity machinery; replace old record/description templates with the revised schema |
| Old questions, labels, raw responses and measured reports | Preserve as historical evidence/regressions, separate from new source-first questions and confirmation data |
| UI examples, old mode switches, scripts/docs and tests | Update active examples/entry points; remove dead controls, duplicate runners and obsolete assertions once equivalent supported behavior is covered. Keep meaningful historical replay tooling clearly labeled |

**New vectors:** publish a new FAISS generation even if the embedding model stays the same. New/changed row, series, figure and passage texts need embeddings. Exact unchanged embedding inputs may reuse model/settings-bound cache entries, then receive the correct new record/source mappings. Never reuse old vector-to-record IDs, modified-chunk embeddings or stale ANN/cost files just because dimensions match. No need to discard correct original source files or recompute identical embeddings for appearances.

**Retirement order:** inventory → replacement contract → small working generation → equivalence/source checks → switch application defaults → remove dead active code/configuration → archive large superseded derived data. The three-paper switch is a development switch, clearly labeled; it must not claim the remaining 97 papers are part of the new generation. On pilot completion, expose the pilot and mocks as the normal demonstration datasets, with legacy reproduction separate.

No silent fallback from an unavailable new index to an old corpus. Source/model/schema/generation identity should be visible in diagnostics. Before deleting a large artifact, verify a preserved copy or a pinned reproducible rebuild path, check references and record its disposition. A branch preserves committed source, not ignored local datasets. Keep the baseline's only irreplaceable source/experiment artifacts; remove disposable duplicates and stale builds once reference checks pass. Old reports remain valid descriptions of their original runs, not results of the revamp.

## Small milestones

Complete each milestone with a short change/result note. Review failures that affect the next step; do not repeat broad sweeps or re-run unchanged studies. No mandatory user-approval pause between routine milestones.

### M0 — Preserve the baseline · complete

- Commit the existing branch and create this branch from that exact commit.
- Retain old generations, references, results and raw outputs; keep secrets out of Git.
- Baseline verification already recorded: 158 tests pass, Ruff passes, delivery verification passes. Do not present these as tests of the future pipeline.

### M1 — Freeze the paper cohort and evidence inventory · complete

Completed 2026-10-17: all 15 provisional papers retained after a layout/type review of 257 detected regions (93 table and 164 picture detections), with six original source-page checks, 22 linked panel views and explicit caption/detection issues. [Report and frozen inputs](revamp-pilot-cohort.md). No VLM calls, new vectors, schema migration or runtime data publication occurred. These counts do not establish detection recall or extraction accuracy.

- Inspect the provisional pool's extracted regions and source pages; fill only genuine coverage gaps.
- Record 12–15 paper/version/PDF hashes, inclusion reasons, region types and known extraction difficulties.
- Classify each picture as chart, diagram, screenshot, mixed or unresolved; split multi-panel regions where useful and preserve parent links.

**Done when:** a reproducible cohort manifest and inventory explain what is included, excluded and unresolved. No new full-corpus inference is needed for selection.

### M2 — Define records and the question blueprint · complete

Completed 2026-10-17: isolated executable `evidence-v3-design1` contracts and JSON schemas, three source-bound round-trip examples, 26 development question drafts and scoring-only source/operation mappings. The original assistant-chosen 120/80/40 allocation was superseded by the user: keep the 26 drafts for the 15-paper pilot and add only for concrete coverage gaps. Full 100-paper evaluation is deferred. [Contract decisions and limitations](revamp-evidence-contracts.md). No new evidence ingestion or runtime data publication occurred.

- Specify versioned region, table/row/cell, chart/panel/axis/series/point, passage, configuration, measurement and coverage contracts.
- Define nulls, units, exact/approximate values, duplicate identity, comparison compatibility and source anchors before writing indexes.
- Draft natural-language question families against source evidence, then separate inference inputs from scoring-only records. Freeze fresh confirmation questions before tuning on them.

**Done when:** representative real records round-trip through the schema and queries have unambiguous intended populations/operations. Schema fixtures do not imply extraction success.

### M2a — Audit dependencies and freeze the migration list · complete

Completed 2026-10-17: static import/caller audit of 157 Python files, manual API/UI/CLI and descriptor review, five cost-model bindings covering 15 protected files, and a [migration ledger](revamp-migration-ledger.md) with replacement modules, safe retirement milestones, generation layout, embedding reuse and rollback rules. No current module was proved safe for immediate deletion; no runtime or data was removed.

- Confirm the preliminary cleanup map against actual runtime imports, API/CLI handlers, scripts, tests and source/index/model descriptors.
- Record keep/adapt/replace/archive/remove decisions with replacement names, callers and the milestone at which retirement becomes safe.
- Define new generation paths, schema versions, active-descriptor switches and a rollback/rebuild route. Identify embedding-cache reuse precisely and account for local ignored data.

**Done when:** implementation has a concrete migration ledger and no component is deleted merely because its name or old result looks obsolete. This is a small inventory step, not a full rewrite or another broad evaluation.

### M3 — Build the source/context adapter on three papers · complete

Completed 2026-10-17: `revamp/source_adapter.py` builds isolated, immutable `evidence-source-context-v1` candidates from pinned sources. [Saved descriptor](../data/revamp/source-context-v1/manifest.json); generated packs stay under ignored `data/revamp/generations/`. No model calls, new indexes, accepted measurements or runtime switch.

| Paper | Detected regions (tables/pictures) | Passage chunks | Original PDF words |
| --- | ---: | ---: | ---: |
| WebVoyager | 33 (4/29) | 159 | 11,182 |
| AutoWebWorld | 15 (7/8) | 153 | 12,670 |
| WALT | 11 (3/8) | 83 | 8,362 |
| **Total** | **59 (14/45)** | **395** | **32,214** |

All 1,118 raw text elements, raw table grids, captions, hashes and PDF coordinates are retained. Traversal respects groups and region ownership; chunks preserve paragraph character spans, section ancestry and word links. Budget is a deterministic UTF-8/lexical estimate (384 units, at most 48 overlap), **not an exact model-token count**. References/page furniture/region-internal labels stay out of default prose retrieval; appendix prose resumes after References. Two WALT panel views retain parent context without claiming panel attribution.

Context links distinguish explicit captions/footnotes, label-reference candidates and bounded spatial candidates. WALT's overlapping table/composite-figure detections are linked; the missing composite caption is available as an explicitly ambiguous overlap candidate. Nine detections lack their own caption links (including logos/screenshots); 17 mention associations remain unresolved or parent-only/ambiguous. These are retained source limitations, not extraction accuracy results. No unsupported caption/panel identity is silently filled in. Sample checks covered the evaluator/backbone table, AutoWebWorld's log/dual-axis figure context and WALT's unresolved merged-cell text.

Build: `.venv/bin/python scripts/build_revamp_sources.py`. Check saved packs: `.venv/bin/python scripts/build_revamp_sources.py --check`. Focused verification: 28 contract/adapter tests pass, including 7 adapter cases; Ruff passes. Source-pack checks verify hashes, literal raw grids/text, chunk coverage and source links. Original M2 remains in Git; the current M2 manifest is explicitly revised for the user's 26-question policy. The historical dependency audit was not rerun. No legacy module is ready for deletion solely because this isolated adapter exists.

- Reuse Docling output and PDF coordinates; preserve original grids, words, captions, crops and hashes.
- Link captions, nearby explanatory text, footnotes and referring passages without mixing unrelated panels or tables.
- Chunk by section/paragraph and token budget; retain section headings, page/paragraph anchors, parent links and bounded overlap. Exclude references/headers from default retrieval while preserving raw text.

**Done when:** three structurally different papers yield traceable region/context/passages, with an explicit region inventory and no answer-conditioned extraction.

### M4 — Recover table structure and measurements · complete

Completed 2026-10-17. [Saved descriptor](../data/revamp/table-extraction-v1/manifest.json), staged table candidates under ignored `data/revamp/generations/`, source crops/requests/attempts under `artifacts/revamp-tables-v1/`. All **14 table detections** in WebVoyager/AutoWebWorld/WALT now yield source-grounded quantities: **582 printed values + 16 explicit missing entries**, across **112 rows with accepted quantities**. Uncertainty and printed change annotations are additional fields, not counted as extra values.

Qwen3.6-27B (`qwen36-27b-fp8` served) identifies rows, headers, configurations and source-word IDs from 288-dpi crops plus bounded captions/context. Reconstruction reads actual PDF words, preserves decimal strings/merged labels and verifies row/leaf-column geometry. Missing dashes stay missing; `49K` remains an abbreviated thousand-count; WALT's `36.4−4.3%` keeps the main score and printed change separately. Model direction claims without source arrows stay unknown.

The initial plain-JSON phase was unreliable: literal labels instead of IDs, omitted duplicate label columns, and unsupported context/unit claims. Its 26 requests and failures remain preserved; the qwen3-vl-32b fallback did not solve that interface problem. Nine bounded native-schema corrections and one width-constrained diagnostic brought the total to **36 saved requests**. The width diagnostic still failed source geometry; it is retained. WebVoyager's original valid ID-bearing cells were recovered through a separate, logged source-label adapter: uniquely match literal headers to aligned PDF words and row labels to their already supplied source label cells. No numerical cell changed. Broken JSON, missing columns and invented numbers are never repaired this way. Prefer constrained IDs plus source grounding for future ingestion rather than repeating the plain-JSON comparison.

**49/49 source-sample targets** match their expected printed main values, row/column attribution and requested uncertainty. Targets span all 14 detections and were frozen before model calls; this is agent-authored development evidence, not independent human gold, full-table semantic accuracy, detection recall, or the 26-question QA run. Spot checks also confirmed WebVoyager's human/automatic evaluator strata and WALT's tool/parser/verifier fields. No model call uses questions or scoring references.

At the original M4 checkpoint: **62 printed values have unestablished units**, one proposed context fails exact quote binding, and 16 empty cell proposals from four extra WALT rows remain unresolved. **129 repeated source-word claims** are flagged as duplicates and excluded from accepted results. Do not equate the 146 model-proposed rows with real rows or use unknown units/conditions as verified execution metadata. Source-grounded acceptance is a staging check; final semantic/index publication gates belong to M6. Model metric/condition descriptions remain candidates unless checked; original proposals, failures and corrections remain available.

Focused checks: **45 revamp tests pass** (17 table-ingestion cases), Ruff, source-pack validation and saved-response reconstruction pass. No new RocksDB/FAISS generation, chart interpretation, engine activation or mock generation. Questions remain the existing 26 drafts.

Rebuild final candidates from saved responses only: `.venv/bin/python scripts/ingest_revamp_tables.py --finalize-saved`. Verify: `.venv/bin/python scripts/ingest_revamp_tables.py --check`. Running without flags verifies the existing checkpoint; it does not repeat inference. The initial plain-JSON runner is historical and explicitly selected with `--run-initial`.


- Use the Qwen3.6 candidate for difficult header/row/condition interpretation and numerical extraction; reuse trustworthy Docling/geometric data rather than needlessly transcribing it again.
- Preserve printed tokens, decimal strings, header paths, missing cells, units, uncertainty, method variants and evaluator/protocol conditions.
- Reject truncated/invalid outputs; normalize harmless outer JSON fences only. Retry unresolved regions with bounded crops/context or the alternate candidate, retaining attempts.
- Compare sampled values **and attribution** against the source. Literal presence or valid JSON alone does not establish a correct record.

**Done when:** accepted rows and unresolved/rejected cases have reasons, source links and measured value/attribution coverage. Do not fill missing cells by inference.

### M4a — Reliable automatic table ingestion · complete

User-requested hardening after M4. Forward ingestion now uses `revamp/reliable_tables.py`; `table_extraction.py` and the M4 runner remain frozen/reusable source-validation and historical replay components. [Metadata replay](../data/revamp/reliable-tables-v2/metadata-replay.json), [six-table run](../data/revamp/reliable-tables-v2/sample-run.json), [source checks](../data/revamp/reliable-tables-v2/source-sample-results.json).

- Native constrained JSON is the first request. Cells explicitly name column IDs; the identifying label appears once and can be physically anywhere. This removes the duplicate-label/positional-width failure. Original PDF words still supply all numbers; a formatting model never rewrites them.
- Header/row/group rules resolve named units (steps, seconds, counts, dimensionless Kappa). An unchanged quote with one exact source match can automatically repair its paragraph reference. A percent sign in an unrelated table section cannot establish another field's unit. Replay resolved **9 units and 1 context link**, reducing the original 62 unknown units to **53**, with all **582 printed values** unchanged and zero model calls. Unmarked scores remain unmarked.
- One VLM call normally; at most **one automatic correction** for invalid/truncated output, bad source/column/configuration links or uncovered quantity words. This logical request cap is separate from the existing bounded HTTP transport retries. Persistent failures become partial/quarantined records with source/attempts retained; no interactive follow-up or silent acceptance. Duplicate word claims are counted once. Unknown units alone do not cause repeated calls.
- Every table carries a context bundle: paper identity, caption and explanatory/setup passages, stable passage IDs, original text spans, PDF/document hashes and source anchors. These are ready for RocksDB records and FAISS references in M6. Original passages remain authoritative; paper context does not establish baseline properties or comparable experimental conditions.
- Fresh-format test: **6/6 tables passed source/format/coverage checks on their first call**, six live requests, across five papers. Includes the split WebVoyager table, WALT ablations, costs, hierarchical headers, WebArena configuration flags and Agent-E's multi-metric sections. **26/26 sampled cells** match values, attribution and requested uncertainty; these are cell targets, not the 26 pilot questions. Development references/exposure are disclosed in the scoring file; no independent accuracy/generalization claim. Some model proposals still duplicate rows; the deterministic gate excludes those duplicates.
- **59 focused revamp tests pass**, including 14 new hardening cases; source/replay checks and Ruff pass. The correction/quarantine path is tested with injected failures; no live correction was needed in the six-table run. No extra formatting-model call, new indexes, engine change, chart interpretation or full-corpus run.

Rebuild metadata/results without inference: `.venv/bin/python scripts/ingest_reliable_tables.py --rebuild-saved`. Verify: `.venv/bin/python scripts/ingest_reliable_tables.py --check`. The explicit `--run-sample` performs the bounded development run; `run_pipeline(case, send)` is the reusable ingestion entry for M9. Historical M4 source/model artifacts remain unchanged. Proceed next to M5 only when requested.

### M5 — Interpret charts and other figures · staged implementation complete

Completed on the **45 detected picture regions** of the three-paper slice. `revamp/figure_extraction.py` uses Gemma for panels, axes/scales, legend/series links, diagram components and screenshot candidates; Qwen selects bounded chart-value samples. Original captions/context, native PDF words, source crops and model responses stay linked. Two logos are excluded; embedded research prompts are retained strictly as data. The [saved descriptor](../data/revamp/figure-ingestion-v1/manifest.json) records all regions and unresolved fields. This is staging, not production activation or certified visual semantics.

The **14 native-PDF printed chart values** match the development source targets; six GAIA values also match series/category attribution. Log-x structure, dual-axis metric/series associations and selected diagram components pass their sample checks. The [source sample](../data/revamp/figure-ingestion-v1/source-sample-results.json) retains **37/41 passing correlated field checks**, with all four sampled unprinted line endpoints unresolved. These are exposed agent/source development references, not independent human gold or the 26 pilot QA questions.

Important failures are preserved: Qwen copied tick-text positions instead of curve points; an image/axis check rejects unsupported positions. Low-resolution raster OCR returned wrong numbers, so raster chart OCR now uses original-PDF **432-dpi** renders, and **all OCR-only numerical proposals remain quarantined separately**, even at high OCR confidence. High resolution improves some text but does not establish numeric/attribution accuracy. Scatter color decoding and dense raster bar digitization remain unsupported. One mixed table/horizontal dual-metric plot has unresolved series-axis links. Invalid individual ticks/series are isolated without discarding supported captions/components; small panel overflow is clipped to the source image with the original rectangle retained. No model-written narrative, unreviewed OCR or unverified diagram edges enter the search description.

Normally one request per stage, at most one automatic correction, with exact-input response caching. Development failures and superseded requests remain in ignored artifacts and are counted separately from selected final requests. **79 focused tests and Ruff pass**. Rebuild from saved responses with `.venv/bin/python scripts/ingest_revamp_figures.py` (no new inference); verify hashes/reconstruction with `--check`. Only explicit `--run` allows new inference. The optional Tesseract CLI supplies TSV words/confidence/geometry; unavailable/failed OCR is explicit. No new RocksDB/FAISS generation, embeddings, engine, mocks or UI was activated. Stop before M6 as requested.

- Use Gemma for chart panels, axes/scales, legends, series/conditions, supported trends and comparison exceptions.
- Use Qwen3.6 selectively for numerical points/labels when needed; store visual estimates with declared tolerances and distinguish them from printed numbers.
- For diagrams/screenshots, test Gemma on a few examples first; retain caption + grounded description, adding components/connections only where validated. Unsupported figure types remain explicit.
- Derive searchable descriptions from accepted structured fields. Keep unchecked narrative notes separate; do not publish universal superiority, significance or causal claims from appearance alone.

**Done when:** each region has a useful accepted representation or an explicit unresolved status. Axes/legends remain linked to the right series; absent error bars do not mean zero variance. Dense curves have declared sampling coverage.

### M6 — Publish a searchable three-paper generation · complete

Published an isolated, immutable `evidence-published-pilot-v1` generation, identified by [the development descriptor](../data/revamp/searchable-pilot-v1/manifest.json). Code: `revamp/representations.py`, `store.py`, `embeddings.py`, `publication.py`; entry point: `scripts/publish_revamp_pilot.py`. It preserves original source-local payloads and adds namespaced records/foreign keys; the M2 design examples are not ingestion inputs.

- **RocksDB:** 5,838 records, including all **395 original passage chunks**, 59 regions, 150 source rows/configurations, 612 measurement records (including missing/candidate values), source text/pages/anchors, conditions, metrics and 473 context links. Original image/PDF files remain referenced. Four source-checked forward-table results replace their historical counterparts only after confirming identical numerical source facts; the other ten use M4a metadata replay.
- **FAISS:** **556 actual Voyager vectors**, 2,560 dimensions, `qwen3-embedding-4b`: 394 passage representations, 112 contextual table rows, 41 original-caption/source-label figure representations and nine native-label chart series. The remaining passage is email-only: preserved in RocksDB, excluded from embeddings. Unverified OCR, model narratives and diagram-edge claims remain stored candidates, outside the embedding text.
- **Numerical access:** 529 printed table values with established units, indexed in both directions with exact fixed-scale integer coverings across **76 source-column groups**. Decimal references verify ordering, including precision beyond float64. All original records remain stored; missing values, 53 unestablished units and 14 pending-attribution chart values do not enter these numerical indexes. A source-column group is explicitly **not** a verified scientific comparison scope.
- **Publication and identity:** validate paper/source/record/vector foreign keys and postings; match the FAISS matrix, vector metadata RocksDB and canonical records; ready marker precedes atomic descriptor replacement. Readers reject mismatches. Two workers embed bounded, exact-text-deduplicated batches; hashes allow restart. Endpoint/served-model checks plus a repeated compatibility-anchor vector guard embedding/query continuity, without claiming an exposed model weights revision. Initial document build: 23 live embedding requests; cached rebuild: 23 stage hits, zero new requests.
- **Verification:** **93 focused tests and Ruff pass**, including failed-publication/tamper tests, cache/corruption checks and numerical coverings. Saved generation/probes replay with no network. Six frozen development source-region retrieval probes return the intended region in the top five for **5/6**, and rank six for the AutoWebWorld four-stage pipeline probe. Preserve that miss; these are retrieval checks, not the 26-question QA evaluation or end-to-end answers. Three actual RocksDB metadata/ordered lookups retain original source-word links. [Saved retrieval results](../data/revamp/searchable-pilot-v1/retrieval-checks.json).

Commands: `--prepare` validates representations without DB/model work; `--embed --probe` explicitly allows document/query embedding calls; no flags rebuild from saved document embeddings; `--check` verifies stores and replays saved probes without network. The existing app descriptors, legacy generations, planner/costs, mocks and UI are unchanged. **Stop before M7**, per the user's single-step request.

- Write authoritative entities, relations, postings, ordered/covering numerical records and statistics to a new RocksDB generation.
- Embed actual passages, contextual table rows, chart series and supported figure descriptions, linked back to full records. Split large units deterministically and avoid duplicate evidence crowding the results.
- Keep `qwen3-embedding-4b` initially, with the same model/dimension for queries and indexed texts; test representation/relevance before proposing another embedding-model sweep.
- Verify foreign keys, source links, index membership, generation identity and resumable/atomic publication. Never combine vectors and metadata from different generations.
- Reuse exactly matching embedding-cache entries; recompute changed representations and construct fresh FAISS/RocksDB indexes and record mappings.

**Done when:** representative lookups, numerical access and semantic retrieval reach the correct new records; historical generations remain reproducible.

### M7 — Connect natural language to the actual planner — complete

- Update entity/scope resolution and adapters to the new row/series/evidence schema; reuse existing operators where contracts still hold.
- Represent filters, projection, operation, grouping, ordering, semantic predicates, units, approximation and completeness in the internal typed query.
- Route numerical, semantic and hybrid questions through the dispatcher. The evaluator must not bypass it by directly calling the answer synthesizer.
- Return useful partial evidence with explicit missing requirements, or one simple clarification when necessary; never silently relax a requested condition.
- Switch the development API to the new three-paper descriptor explicitly. Keep legacy replay separate; retire replaced default dispatch branches after the source and execution checks pass.

**Done when:** real API requests exercise RocksDB-only, FAISS-based and combined evidence execution with truthful traces. Having several candidate plans does not imply every candidate is eligible for every question.

M7 checkpoint: `revamp/query.py` resolves ordinary-language templates, with one bounded cached Qwen call for richer wording; `revamp/runtime.py` validates a typed request, estimates eligible alternatives and executes the selected route. Reporting paper, source column, literal row predicate, bounds/order, representation kinds, projection, units and completeness stay explicit. Numerical values remain within one eligible source column; unsupported conditions/operations clarify or refuse. Semantic output is original evidence, not a synthesized answer. Combined output joins measurements through explicit document references to retrieved evidence, not a semantic shortlist claimed to prove a global optimum.

Physical alternatives: measurement scan, region-posting/filter/rank, ordered covering index; exact FAISS subset-first/global-first; each vector route combined with a posting or scan source join. Positive analytical costs use current counts/record sizes and a disclosed hybrid-fanout prior. **These are initial work units, not calibrated latency predictions.** Selected routes can lose on observed time; M11 fits/test costs. Only selected execution normally runs; the optional comparison actually executes eligible alternatives and verifies record agreement. Application read/byte counters, request-local source reuse, startup catalog work and language/embedding/execution times are exposed separately.

Activation is explicit in `artifacts/revamp/active.json`, pinned to the unchanged M6 generation/hash. `evidence serve` now serves the new three-paper app at `http://127.0.0.1:8765/`; `evidence serve --legacy` is the explicit prior-generation replay. Missing/mismatched revamp resources fail closed. No silent legacy fallback, old cost-weight inheritance, answerer bypass or old-module deletion. The new UI has one question box, three initial examples, expandable examples, Evidence/Planner/Details tabs, source crops and real route comparisons.

Verification: 16 new focused runtime cases plus the existing revamp and server/CLI regressions pass (105 tests across the selected files). Live HTTP checks cover a table minimum, WALT retrieval, combined source-graph retrieval, cross-paper retrieval and a vague WALT-score clarification; executable alternatives agree. See [the compact integration trace](../artifacts/revamp/m7-smoke-summary.json). This is **not** an answered/scored 26-question QA run, source-relevance accuracy or planner calibration. A first Qwen translation mistakenly narrowed a reporting-paper question to its own row; the failure is retained, the general language template/prompt was corrected and a regression added. A truncated long-ID proposal and a later over-narrowed score scope were also caught; constrained short column aliases, readable invalid-output clarification and an independent generic-score ambiguity gate address those cases. Richer Qwen resolution remains slow on a cold request and its general accuracy is unestablished. Browser checks cover the normal input/result/planner/source flow, keyboard tabs and mobile layout. **Stop before M8.**

### M8 — Add the necessary database operations

- Retain filters, thresholds, top-k, count/sum/mean/min/max and same-context differences; validate them on new evidence contracts.
- Add projection/late materialization, GROUP BY, DISTINCT/COUNT DISTINCT and bounded evidence/configuration joins incrementally.
- Support deterministic absolute difference, percentage-point change, relative change and ratios with unit/denominator checks; guard division by zero.
- Define missing-value counts, group compatibility, duplicate identity and weighted versus unweighted means. Never average different metrics/conditions into a scientific result by default.

**Done when:** operators agree with independent Python Decimal/SQLite test references. SQLite is a verification oracle, not the application execution engine. Diagram/semantic claims remain supported evidence, not invented numerical columns.

### M8a — Improve the initial estimator on the working operators

- After M8, replace hand-set weights with measured operator/setup costs over the current three-paper generation. Include actual source fetching/materialization, vector subset construction and join fan-out; keep language/embedding/synthesis latency separate.
- Use one focused calibration pass and a separate validation set covering scopes, selectivities, result limits and supported operations. Compare equivalent eligible routes, retain misses and report prediction error and selection regret without forcing route diversity.
- Identify small-data timing noise and unsupported scale extrapolation. Full scale calibration remains M11, after the larger pilot and schema-aligned mocks exist; repeat measurements only for changed operators/data or unresolved failures.

**Done when:** the app uses the measured initial model and shows estimates versus observations with its remaining errors. A better fit alone does not establish better route selection.

### M8b — Add grounded answer synthesis and improve the UI

- Add one Voyager language-model synthesis stage downstream of the common dispatcher. Supply retrieved evidence, database-computed values, source IDs and coverage limitations; validate citations and numerical claims against that packet. Unsupported or insufficient evidence must remain explicit. Choose the model with a small focused check, not a broad sweep.
- Keep exact arithmetic in database operators. Synthesis cannot change the selected evidence population, bypass the planner, invent chart values or fill missing evidence from model memory. Record synthesis model, request provenance and latency separately.
- Improve the interface now: concise answer first, readable inline citations, easily opened source crops/passages, clear loading/error/clarification states, and less repeated text. Preserve one NL input, three initial examples, browsable additional examples and keyboard/mobile accessibility.
- Include a compact extraction-pipeline view and charts comparing eligible plan estimates with actual execution when measured. M12 extends these using scale results.
- Keep the detailed planner view optional and understandable: selected operators, eligible/rejected alternatives, estimated versus observed costs and work. M12 handles the final dashboard/demo polish after pilot and scale results exist.

**Done when:** numerical, semantic and combined queries produce readable source-grounded answers through the real API/UI; focused checks catch unsupported citations/numbers, and the interface remains easy to navigate. Do this before M9's final-answer evaluation. No existing model or QA accuracy claim carries over automatically.

M8 checkpoint: exact relational/arithmetic operators and an evidence-only Qwen writer are implemented. Initial warm operator calibration on the three-paper generation used79 calibration probes and45 validation probes:41/45 within20% of the fastest route, median regret1.0. Selected routes: N_ORDER22, N_POST5, N_SCAN2, P056, P062, P05_POST6, P06_POST2. This is operator validation, not source-QA accuracy or scale validation.128 focused ingestion/store/runtime/operator tests passed; final expanded-generation checks follow publication.

### M9 — Expand ingestion to the full pilot and finish QA

- Process the remaining selected papers using the working staged pipeline; retry only unresolved regions and record calls, time and coverage.
- Finish source-supported answers and scoring references for the existing **26 pilot questions**. Add a few questions only for demonstrated evidence/operation gaps; no fixed expansion quota.
- These 26 questions are development material. If adding fresh confirmation cases, freeze wording/references before tuning/prediction and disclose prior exposure. Keep related paraphrases/evidence in the same split where possible. Discuss 100-paper evaluation separately.
- Check relevant-evidence retrieval, operation execution and final answers separately; use source checks and deterministic arithmetic, with convenient optional human review of disagreements.

**Done when:** all questions have source-supported answers or explicit ambiguity/unanswerability, and all failures are reported. Freeze references before evaluating; do not remove questions because a route/model fails.

Current M9 repair: `grounded_query.py` nominates source tables, compiles against native row/column/configuration aliases, and audits against the original question. `native_index.py` persists additional column postings and exact-decimal covering keys; `native_ops.py` executes actual scan/posting/ordered alternatives. `grounded_runtime.py` runs multiple logical operations independently through the planner and exposes per-operation timings. Numerical prose is rendered from executed facts; semantic prose still uses the checked writer. Recovery versions v3/v4 retain earlier candidates and add 320 source-grounded values; dense tables remain incomplete. No QA references enter inference. A schema rejection and a scope-model condition invention were discovered and fixed rather than counted as successful answering.

Continuation authorized 2026-10-18. Keep steps small:
1. Separate the active runtime and semantic/hybrid operators from old PilotAPI/query resolution; retain legacy only for explicit replay.
2. Repair dense-table structure and metadata using native Docling/PDF geometry plus bounded VLM interpretation; preserve source identities and existing candidates.
3. Finish missing relational predicates/joins and usable chart evidence; run focused checks for changed cases, then one consolidated quality scorecard.
4. Continue M10–M12 below: aligned mocks, scale/cost evaluation and the clean teaching dashboard. Do not force route diversity or replace missing evidence with plausible answers.

### M10 — Generate schema-aligned mock evidence

- Begin with 1K fictional measurements and their related papers, configurations, regions, cells, chart series/points and passages; check relationships and known query answers.
- Scale to nested **1K/10K/25K/50K measurements** with complete related entities. Publish separate entity/vector/series counts; 50K does not mean 50K papers or total records.
- Produce matching FAISS texts and RocksDB facts, varying method/configuration content and predicates meaningfully. Deduplicate embedding computation, but avoid a few repetitive templates masquerading as rich relevance evaluation.
- Include controlled selectivity/correlation/fan-out, nulls, conflicts, incompatible conditions, approximate points and sparse/dense groups. Separate calibration/evaluation seeds; distinguish controlled scenarios from source-informed simulation.

**Done when:** integrity and independent query references pass, both stores describe the same fictional evidence, and no mock result can be confused with a real paper claim. No need to render 50K charts or run VLMs on generated records; use a small rendered set only for ingestion tests.

### M11 — Refit costs and demonstrate justified route changes

**Bounded study delivered:** 27 pooled calibration/19 separate validation probes; 17/19 near-fastest choices across real/1K/50K data. Five selected route IDs across numerical, semantic and hybrid families; all eligible outputs agree. Source/materialization bytes and setup floors are modeled. Prediction quality remains weak at 1K; fixed and simple-work comparisons do not establish universal superiority. See [saved-sample summary](results/bounded-planner-checkpoint-v1.json). No further broad sweep or validation-driven fit is planned. The criteria below remain the original design, not claims of fresh/cold/external validation.

- Extend the M8a initial model to the expanded pilot and new mock scales; this is the full scale validation, not a repeat of an unchanged three-paper experiment.
- Refresh counts, predicate/group cardinalities, numeric distributions, vector subset sizes and join fan-out for the new generation; measure estimation error as well as execution cost.
- Calibrate operator costs on calibration workloads only, including scans, postings, seeks, bytes/fetches, vector comparisons/setup, joins, grouping/distinct, planning and materialization. Use positive setup terms where warranted; handle zero-result cases explicitly.
- Freeze query/seed/workload definitions before fitting. Compare every eligible alternative on equivalent output/exactness contracts, randomizing benchmark order and reporting warm/cold state and cache/build costs separately.
- Evaluate the cost planner against scan, strongest applicable fixed strategies and a simple rule; report route counts by query family/scale, p50/p95, prediction error, total-time regret and losses. Report absolute time alongside ratios near the timer floor.

**Done when:** at least three strategy families are demonstrated with actual executions and correct results, including cases where eligible alternatives change winner with selectivity/scale. Aim to exercise all five families below where supported. This is a demonstration target, not permission to force routing. If a route never wins, investigate its costs/applicability and simplify or document it rather than falsify diversity.

### M12 — Deliver the pilot dashboard and expansion decision

**Physical rebuild gate passed:** current canonical RocksDB, native posting/Decimal indexes and FAISS were rebuilt in a fresh temporary directory from saved inputs. All records/mappings and three exact neighbor probes passed; source inference was not rerun. [Result](results/revamp-rebuild-v1.json). Final answer-quality acceptance and the expansion decision remain open.

- Finish the UI improvements begun in M8b using the actual pilot answers and scale/planner results; substantive usability cleanup need not wait until this milestone.
- Keep one NL input, exactly three initial examples, and a browsable list of additional questions. Keep real and mock datasets clearly labeled.
- Show evidence/results first; optional tabs show source crops/passages, the chosen plan, eligible/rejected alternatives, estimated/actual work, group/coverage counts and uncertainty.
- Provide a compact demo spanning tables, chart comparisons, a diagram/method query, arithmetic/aggregation and a hybrid query. Show observed alternate costs only when those alternatives were actually executed.
- Publish the pilot scorecards and known failures. Expand toward the original 100 papers only after the contracts, source links and representative queries work; otherwise fix the concrete bottleneck first.
- Finish the migration ledger: remove dead active modules/controls/scripts and stale configuration, update docs/CLI examples/tests, and archive superseded derived generations without losing source or frozen experiment evidence. Verify no live entry point loads legacy data by accident.

**Done when:** a clean-start walkthrough executes the real API → resolver → planner → stores → evidence/result flow, and another agent can reproduce the pilot from pinned inputs/caches. No full-corpus success claim follows automatically from this pilot.

## Question collection

The **26 existing development drafts** cover all 15 papers and all eight families below (7 easy, 13 medium, 6 hard). Keep them as the pilot starting set; add only for concrete gaps discovered during ingestion/execution. The former 120 target was an assistant choice, not a user requirement. No fixed total or split is planned for the later 100-paper collection.

| Primary family | Current drafts | Example shape |
| --- | ---: | --- |
| Source lookup and attribution | 3 | What is this method's reported score under the stated evaluation? |
| Filtering, ranking and thresholds | 3 | Which configurations exceed a threshold within this experiment? |
| Aggregation, grouping and distinct | 4 | What is the mean score by backbone under comparable conditions, and how many results contribute? |
| Arithmetic and paired comparisons | 3 | How much did adding this component change the score? |
| Chart interpretation | 3 | Which categories worsen despite a better overall average? |
| Semantic passages/diagrams/qualitative evidence | 4 | How are planning and execution connected in this architecture? |
| Hybrid evidence and numerical operations | 3 | Among configurations supported as using reusable skills, which has the best comparable score? |
| Missing, ambiguous, conflicting or incompatible evidence | 3 | Can these two reported numbers actually be compared? |
| **Total** | **26** | Mix direct, multistep and challenging questions |

Questions should sound natural, without requiring table numbers, extraction IDs or exact figure references. Explicit source references remain optional. Difficulty should come from useful reasoning, evidence linking and operations—not obscure wording. An answer may correctly explain that a requested comparison is unsupported.

Do not derive every question from already accepted records: source-first questions must expose missing extraction. Keep questions with absent evidence. Track coverage of papers, table/chart/figure/text types, operation combinations and failure cases, not only total question count.

## Planner families and why each can matter

Reuse existing P01–P12 implementations behind these five understandable families. Old identifiers remain traceable; every operator has explicit applicability. Additional cache/summary variants are optional only when valid state exists.

| Family | Plausible advantage | Demonstration shape |
| --- | --- | --- |
| Scan/stream aggregation | Broad population, little filtering, small data or most rows required | Count/mean over a declared compatible population |
| Metadata-first restricted access | Selective paper/method/condition predicates | A specific study/condition, then fetch or restricted vector search |
| Ordered/covering numerical access | Top-k, extrema and bounded ranges; avoid reading full evidence | Highest scores or threshold queries within scope |
| Global/partitioned vector access | Broad semantic discovery with few restrictive metadata filters | Find relevant method passages or figure descriptions |
| Numerical/semantic joins | Combine supported method properties with measurements | Filter by source-supported capabilities, then rank/aggregate; compare hash versus index nested loops |

For comparisons, alternatives must answer the same question over the same eligible population. A semantic top-k shortlist cannot replace an exhaustive maximum. ANN needs an explicit approximation contract; use exact access for the initial correctness baseline. A figure-description question should not be forced through a numerical route for variety.

The real-paper questions measure source usefulness; a separate reproducible scale workload varies selectivity, scope, group size and semantic/numerical correlation on mocks. Label curated crossovers openly. A very small real corpus may favor a scan, and a strong fixed route may legitimately dominate one query family. Report that result along with the diverse cases.

## Evidence contracts that must survive the revamp

- **Values:** original string plus parsed decimal, raw and normalized units/conversion, uncertainty, exact versus visual-estimate status. Existing float indexes cannot silently claim arbitrary-precision ordering; define/test decimal-safe keys or explicitly restrict their supported precision/range.
- **Ownership:** source paper, reporting group, actual method/configuration, dataset/split, evaluator/protocol and conditions. Do not assign the reporting paper's architecture to baseline rows.
- **Source:** PDF/page/region/cell or series identity, bounding boxes/word IDs where available, crop hash, model/prompt/schema/context versions and attempts. Initial region-only anchors are labeled as such.
- **Coverage:** accepted/rejected/unresolved status, annotated targets recovered, eligible/examined counts and skipped regions. Completeness over stored records is distinct from completeness of original-PDF extraction.
- **Semantics:** evidence-grounded true/false/unknown. Similarity or a method name is not proof of a scientific property; unknown is neither false nor zero.
- **Reproducibility:** immutable generations, stable IDs, pinned models/settings, bounded retries, response completion/schema validation, separate scoring inputs and manifest hashes. API failures remain failures; cached replays are distinguished from live latency.

## Success measures and practical checks

Before M4–M5 confirmation, freeze which source targets, tolerances and acceptance rules will be scored. Before M11 evaluation, freeze cost workloads and activation criteria. Never pick a threshold after seeing confirmation results and call it prespecified.

| Layer | Measure and required interpretation |
| --- | --- |
| Ingestion | Value recovery, header/condition/axis/series attribution, unsupported claims and explicit missing coverage; count regions as well as fields |
| Retrieval | Relevant-evidence precision/recall against source annotations; exact FAISS-neighbor agreement remains only an operator check |
| Operations | Exact record/aggregate/arithmetic agreement against independent references for the supported contracts |
| Estimator/planner | Cardinality and latency errors, route distribution by family/scale, regret and total-time comparison including planning/hydration; preserve losing cases |
| Answers | Supported requested facts and citations, separately from retrieval and numerical correctness; preserve partial/unanswerable cases |
| Resources | Ingestion calls/tokens/time, embedding/index build time, storage and runtime memory; separate one-time costs from query costs |

Initial pilot targets to freeze at M2: at least 95% recovery of annotated printed numerical targets, at least 90% correct target attribution/axis/condition checks, and at least 85% requested-evidence recovery on answerable source questions. Report chart estimates separately using predeclared tolerances. Every accepted executable record must satisfy structural/source-link checks; all supported exact operators must agree with the independent execution oracle. These are scoped development/confirmation goals, not promised full-corpus accuracy. Report denominators and complete-region/question success alongside field percentages.

For planning, target at least 80% of evaluable confirmation choices within 20% of the fastest eligible total local execution, counting planning and hydration; disclose an absolute timer-floor rule before measuring. Report median/p90 latency and cardinality error even if route regret is good. Compare end-to-end API/model time separately from local database time. Missing a target triggers a bounded failure diagnosis and a documented decision, not deleting hard cases or repeating confirmation until a desired score appears. Further tuning makes that confirmation set development data.

Source review remains lightweight: inspect mismatches and a small stratified sample, provide simple crop/answer cards if Anish wants to review, and proceed without waiting. Agent annotations and model support checks are fallible; record who checked what. No unmeasured claim of human validation or general accuracy.

## Immediate next work

Source-unit normalization is published; both affected arithmetic queries now execute correctly. Source-context retrieval and intent-based representation selection are implemented; ShowUI mechanism retrieval improved, but the planning-ablation case remains unresolved. Source-only ownership ingestion across all 15 papers and typed capability conjunction semijoins are now implemented (see `docs/results/attributes-checkpoint-v1.json`). Combined unit/population headers and all mock attribute scales are now repaired; see `docs/results/units-and-mock-attributes-v2.json`. Next finish bounded final cost validation and whole-pilot QA reporting, then delivery/visual review. Column-owned configurations and broader cross-paper identity remain explicit gaps. Real/1K/10K current cost fits and a second-seed 1K oracle check are saved in `docs/results/source-units-checkpoint-v1.json`; the repeated 25K sweep was interrupted for cost. Remaining larger scale validation must use a smaller frozen workload, not another broad sweep. Finish visual review/delivery after those concrete gaps. The complete 26-question run and five-case typed-protocol follow-up remain separate; do not rerun unchanged suites or pool them into a fictional score. Browser URL policy blocked visual observation; API and JS checks passed.
