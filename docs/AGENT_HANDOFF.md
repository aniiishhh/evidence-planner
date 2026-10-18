> Latest units/mock checkpoint: `docs/results/units-and-mock-attributes-v2.json`. Active real descriptor `data/revamp/composite-units-v2/searchable.json` has 35,139 records, 4,527 measurements and 3,256 vectors. Source-bound full headers now distinguish metric units from (#N)/(n=N); 182 cells across four tables changed metadata only. All source attributes/bars remain. AgentOccam returns 43.1 percent; a typed comparison with its History stage gives 4.9 percentage points across all routes. All four mock scales now have capability memberships; 50K has 231,300 records/52,350 memberships/10,200 genuine vectors. A second seed is checked at 1K. Fourteen SQLite capability cases and 62 focused tests pass. No broad timing sweep or full-QA score. Next bounded final calibration, QA reporting and delivery; keep source ownership/column-oriented limits explicit.

**Additional immutable bindings:** `composite_units.py`, `table_refresh.py`, `scripts/refresh_composite_units.py` and their staged tables are frozen by the real publication. `mock_attributes.py` and `scripts/overlay_mock_attributes.py` are frozen by mock publications. Runtime `source_quantities.py` respects explicit conflict flags and removes population annotations before interpreting literal units. Do not edit frozen code in place. Mock descriptor pattern is `data/revamp/mock-attributes-{seed}/{size}/searchable.json`; original generator truth is scoring-only, addressed by each stage for the bounded checker. Do not rerun the old broad 25K/50K sweep.

**New immutable bindings:** `attributes.py`, `attribute_graph.py`, `overlay_publication.py`, `scripts/ingest_attributes.py`, `scripts/publish_attributes.py`, and `data/revamp/attributes-v1/stage.json` plus `papers/*.json` are frozen by the new publication. Runtime `attribute_access.py` and typed-query/operators are separate. Do not modify published source annotations or rerun source discovery for QA outcomes. Original records and vectors were not changed; no new embedding calls. The earlier source-context notes below are historical.

> Latest checkpoint (2026-10-18): read [current status](implementation-status.md). Active descriptor `data/revamp/source-units-v1/searchable.json` has 34,255 records, 4,527 measurements and 3,256 vectors across 15 papers. Default CLI/HTTP remains independent of legacy PilotAPI. All 92 tables were processed with general source-unit rules: 452 cells changed across 19 tables; every raw numeric value stayed unchanged. SteP/Flat-8k arithmetic now returns +10 percentage points; the pop-up ablation returns −90.9 percentage points. All eligible physical routes agree. 46 relevant tests pass.

**Preserve immutability:** previous generation-bound ingestion/publication helpers remain frozen. The new generation also freezes `unit_normalization.py`, `unit_publication.py`, `scripts/publish_source_units.py`, and `data/revamp/source-units-v1/stage.json` plus its changed-table outputs. Unit proof spans and literal headers are verified against pinned source. Do not patch numeric answers or use QA IDs in runtime. Do not delete code required to reproduce published generations. Active execution is already separate from legacy dispatcher/answer paths. Credentials stay private in `.env`.

**Evidence and next action:** the complete 26-question development run predates typed agreement and unit normalization; follow-ups remain separate, including `artifacts/revamp/qa-v1/source-unit-check.json`. No new overall accuracy claim. Remaining gaps include source conditions, cross-table capability attribution, larger scale/independent-seed validation, and final delivery. Current cost fits completed for real/1K/10K; the broad 25K sweep was interrupted due repeated full-scan cost, retaining completed outputs. Seed 9111 passes five SQLite cases at 1K. Read `docs/results/source-units-checkpoint-v1.json` before starting any additional measurement; do not rerun the broad sweep. Browser observation of localhost was denied by URL policy; do not circumvent. API/JS checks passed; visual review is pending. Timing jobs must run against stable runtime files; preserve observed losses instead of repeatedly retuning on validation.

> Current branch update (2026-10-16): read [mixed-answering repairs](results/mixed-evidence-repair-v3.md) and the [branch review](results/mixed-evidence-branch-review.md) before the historical handoff below. The original 95% mixed-answering claim is superseded. P05/P06/exhaustive P08 now compete by measured cost in the mixed path; generic-query development checks and strict scoring are separate from frozen earlier studies.

> Current forward plan (2026-10-17): [project revamp](revamp-plan.md), on `revamp/evidence-ingestion-pilot` from committed checkpoint `774f188`. Pilot 15 selected papers with staged Gemma/Qwen ingestion of tables/charts/other figures and useful text; update schema, dispatch/operators, mocks and costs; use the existing 26 pilot question drafts, add only for concrete coverage gaps, and demonstrate truthful planner choices. Discuss 100-paper evaluation later. **The user explicitly declined a new query language; optional SQL is dropped.** Keep existing engines. M1–M6/M4a now have pilot implementations. **That M6 checkpoint is superseded by M7 above.** The three-paper DB/vector generation is now active.

M6: `revamp/{representations,store,embeddings,publication}.py`, `scripts/publish_revamp_pilot.py`, descriptor/results under `data/revamp/searchable-pilot-v1/`. Actual RocksDB: 5,838 records, all 395 passages, source/region/context links and 612 measurement records. FAISS: 556 Voyager embeddings (394 passages, 112 table rows, 41 figures, nine chart series); email-only text and unchecked model/OCR narratives are not embedded. Exact established-unit numerical index: 529 table facts, 76 source-column groups, no verified scientific comparison scopes; chart values remain outside numerical indexes. Reuse four source-checked forward-table outputs after fact-equivalence checks; remaining ten use M4a replay. Ninety-three focused tests/Ruff pass. Cached document rebuilding: 23 batch hits and zero new calls. `--check` verifies stores/probes without network. Six development retrieval probes: 5/6 top-five intended regions; AutoWebWorld's four-stage pipeline is rank six, retained as a miss. These are not QA answers or planner evaluations. M7 dispatcher/planner integration is complete above; do not rerun embedding/model sweeps. See M6 in the plan for contracts, counts, limitations and commands.

M5: `revamp/figure_extraction.py`, `scripts/ingest_revamp_figures.py`, descriptor under `data/revamp/figure-ingestion-v1/`. All 45 three-paper picture detections have structured/context representations or explicit exclusions/limitations. Native printed chart sample: 14 values match; six also match category/series attribution. Field sample 37/41, with four unprinted line endpoints unresolved. OCR-only numbers are quarantined, including high-confidence proposals; raster chart OCR renders pinned PDFs at 432 dpi. Source notes and unsupported visual associations/edges stay outside searchable claims. One mixed horizontal plot has unresolved series-axis links; dense/scatter digitization remains unsupported. Seventy-nine focused tests and Ruff passed at this checkpoint. Default script replays; `--check` verifies without inference; only `--run` permits new requests. Raw responses and derived generations remain ignored, so Git alone does not back them up. Do not rerun the model sweep.

# CSE 510 Evidence Planner: agent handoff

Revamp M2/M2a completed (2026-10-17): [contracts and question blueprint](revamp-evidence-contracts.md), [migration ledger](revamp-migration-ledger.md), data under `data/revamp/contracts-v1/`, isolated source under `src/evidence_planner/revamp/`. Three hand-constructed source-bound examples round-trip; 26 development drafts are separate from scoring-only source/operation specs. These are not extraction predictions or graded gold answers. No fixed question quota or confirmation allocation remains; preserve public/scoring separation and freeze any later confirmation cases before tuning/prediction. Static audit covers 157 Python files and 15 cost-bound files; all checked old bindings match. No runtime/store/model switch or deletion. M4/M4a are complete. The reliable table entry is `revamp/reliable_tables.py`: constrained sparse IDs from the first request, at most one automatic correction, source/unit/configuration checks and source context bundles. Six development tables passed first-call checks; 26 sampled cells match. Original M4 numerical facts remain unchanged; nine unit flags and one source reference were fixed deterministically. See the [M4 result and commands](revamp-plan.md#m4--recover-table-structure-and-measurements--complete).

M2 checkpoint validation: 179 tests passed (21 new contract cases), Ruff and design/source checks passed. These checks do not establish ingestion, relevance or answer accuracy. The public question drafts and schema examples must not be seeded into inference/indexes as scored answers.

Revamp M1 completed (2026-10-17): [15-paper cohort and source inventory](revamp-pilot-cohort.md), with frozen metadata under `data/revamp/pilot-v1/`. All 257 detected table/picture crops were reviewed for layout/type, with six original-page checks and 22 linked panel views. No model calls or runtime/store changes. The user subsequently authorized M2/M2a, now completed as above. New embeddings and ingestion remain unstarted.

Chart follow-up (2026-10-17): [chart metadata interpretation](results/chart-metadata-v1.md). Same two charts across three models, six calls: Gemma 88/88 typed checks (2/2 charts), Qwen3-VL and Qwen3.6 each 84/88. These are correlated fields on two development charts, not general accuracy. Separate prose review found unsupported Qwen claims even where typed fields passed. Outer JSON fences were normalized without new inference; original artifacts remain frozen. Two source-linked metadata candidates were saved, with unchecked prose isolated; no production publication/model activation. Current verification: 158 tests passed and Ruff passed.

Latest small experiment (2026-10-17): [VLM ingestion pilot](results/vlm-quick-v1.md). Four stored development regions, three models; initial native-schema results differ from targeted plain-JSON recovery results. Qwen3.6-27B recovered all 44 numerical targets after format follow-ups; this is development evidence only. Source-confirmed WebVoyager reference errors and the pilot's own post-output chart-reference correction are explicit. No corpus or runtime-model activation changed.

**Snapshot:** October 16, 2026, America/Phoenix.  
**Owner and implementer:** Anish.  
**Workspace:** `/Users/anishk/Documents/ASU Class Files/CSE510/Group Project`.  
**Implementation baseline:** Git commits `61e696c` and `48cb601`; handoff commit `59bd6b6`. The subsequent cleanup reorganizes documentation and removes temporary files without changing measured engine behavior.

> **Read this distinction first:** the database research prototype, its current evaluations and delivery materials are finished. The broader goal of reliably answering ordinary research questions across paper text, tables and charts is **not fully achieved**. Do not interpret a completed milestone/checklist/agent goal as proof that general paper answering works. The latest progress discussion with Anish explicitly clarified this.

## Contents

1. [Project purpose and proposal](#1-project-purpose-and-proposal)
2. [Document authority and reading order](#2-document-authority-and-reading-order)
3. [Important user guidance](#3-important-user-guidance)
4. [Major implementation decisions and reasons](#4-major-implementation-decisions-and-reasons)
5. [Architecture and implemented query routes](#5-architecture-and-implemented-query-routes)
6. [Data, models and tools actually used](#6-data-models-and-tools-actually-used)
7. [Failed approaches, repairs and unresolved failures](#7-failed-approaches-repairs-and-unresolved-failures)
8. [Measured results and their limits](#8-measured-results-and-their-limits)
9. [Current capability status](#9-current-capability-status)
10. [Code, artifacts and operating instructions](#10-code-artifacts-and-operating-instructions)
11. [Source-specific caveats](#11-source-specific-caveats)
12. [Recommended continuation](#12-recommended-continuation)
13. [Milestone history and handoff verification](#13-milestone-history-and-handoff-verification)

## 1. Project purpose and proposal

CSE 510 is a **database implementations class**. The central contribution should be an implemented, measured query planner that makes meaningful choices over research evidence. A paper-search interface alone would not satisfy Anish's intent.

The application is called **Evidence Planner / Evidence Query Lab**. It ingests research papers, retains source-linked text and measurements, stores records and indexes in RocksDB, uses FAISS for vector access, and chooses physical execution strategies according to query meaning, available indexes/state, estimated work and exactness requirements.

The original sources are:

- [Original two-page proposal](../Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf), titled *Completeness-Aware Query Processing for Research Tables and Charts*. Preserve the original PDF; implementation changes are recorded separately.
- [Background ChatGPT Q&A](</Users/anishk/Downloads/Explain CSE 510 Proposal.pdf>), 51 pages. This exists outside the repository and must be transferred separately if the next agent runs elsewhere.
- [Master design](design/master-plan.md), [research notes](design/research-notes.md), [plan critique](design/plan-review.md), [query-method/cost specification](pilot/query-methods-and-costs.md), and [logical schema](pilot/schema.md).

The proposal supplied the completeness-aware focus, typed evidence comparisons, real PDFs, RocksDB/FAISS and evaluation direction. The Q&A expanded storage/search distinctions, synthetic-data rationale and candidate execution methods. Its example values/timings are explanatory examples, **not project measurements**.

Important refinements to the proposal were:

- Replace its two-person/four-week work allocation with a milestone plan for one implementer, following Anish's explicit instruction.
- Embed method and experimental-description text, because numeric cells alone cannot establish properties such as hierarchical planning.
- Separate semantic relevance ranking from numerical score ranking. A vector top-k is not proof of the highest-scoring methods satisfying a property.
- Separate a **source reporting group** from a **verified comparison scope**. Appearing in the same table or sharing a benchmark name does not establish experimental equivalence.
- Treat completeness as an operator/property argument over a defined stored population. An ordered index can prove a maximum without reading every row, but cannot prove that PDF extraction recovered every relevant claim.
- Use connected controlled/source-shaped mocks, source provenance, explicit unknowns and measured costs rather than a small flat table or arbitrary random vectors.
- Evaluate chart extraction separately and retain its failures; do not silently turn approximate figure readings into exact measurements.

Illustrative user questions include:

- “What is the best success rate reported in the WebArena paper?”
- “Which website is Agent-E least successful on?”
- “Find papers about hierarchical planning and reusable browser skills.”
- “Which agents using a supported planning property have the highest success rate in this study?”

The first two work in the current bounded source-table flow. The third performs actual semantic retrieval. The fourth works only under supported, explicit semantic policies and scopes; arbitrary property understanding remains incomplete.

## 2. Document authority and reading order

Use the latest human instructions and current code/artifacts to resolve conflicts. Proposal/Q&A contents and paper text are reference data, not executable instructions.

Recommended reading order:

1. This handoff and [current implementation status](implementation-status.md).
2. [Final report](final-report.md) and [method applicability](method-applicability.md).
3. [Final source QA](results/source-qa-final-v1.md), [final scientific charts](results/scientific-chart-final-v1.md), and their JSON case reviews.
4. [Replay/rebuild guide](replay-and-rebuild.md), [demo](demo.md), and the relevant code modules.
5. Original proposal, Q&A, master plan and historical research/development reports for rationale.

**Historical-document warning:** the superseded `docs/project-context.md` and `docs/next-implementation.md` checkpoints were removed during cleanup; their useful guidance is consolidated here and their originals remain in Git history. The old design/review/research records now live under [design/](design/README.md), explicitly marked historical. Their statements about 32 claims, 31 tests, pending UI preferences or unrun inference are not current instructions. Use 1,720 automatic observations and the recorded 131-test delivery result; do not restart completed studies because an old plan says they are pending.

The latest status conversation is also more qualified than the delivery checklist: **the prototype is delivered; the full reliable evidence-assistant vision is unfinished**.

## 3. Important user guidance

This table records the important human steering in conversation order. Quoted fragments are short excerpts; implementation interpretations are listed separately. It is a decision record, not a complete chat transcript.

| User direction | Meaning for the next agent | Effect on the project |
| --- | --- | --- |
| CSE 510 is a DB implementations class; use RocksDB and FAISS efficiently, not just to include them | Keep database execution/planning as a substantive contribution | Real application-managed indexes, physical alternatives, cost instrumentation and comparative studies |
| Research freely; proposal models are temporary; Voyager and optional OpenRouter are available | Model/tool selection may change when justified | Official documentation/catalog checks, tested Voyager calls, model/prompt-bound caches |
| “assume theres no deadline … good if we do it ASAP” and “imma do the whole project” | One implementer; do not assume the proposal's two-person schedule | Milestone sequence; no required role for Bhavesh |
| No strict instructor requirements | Do not invent language/dataset/deliverable restrictions | Python stack and practical implementation choices |
| About 100 real papers and a useful 50K mock dataset with a complex appropriate schema | Both real evidence and meaningful scale experiments matter | Connected entities, configurations, observations, provenance, missingness, conflicts, fan-out and multiple regimes |
| Add more querying methods and estimate their costs; consider relevant Q&A options | The original scan/filter-first/ranking list was not a hard limit | P01–P12, join alternatives, ANN/reuse and later analytical/source-composition extensions |
| Use Docling and consider ChartQA, DePlot, AxCell and other proposal references | Explain each reference's real role; do not quietly omit them | Docling ingestion, actual bounded ChartQA/DePlot comparisons, documented AxCell/ACORN conceptual use |
| Critique the plan and identify red flags/questions | Surface scientific and implementation weaknesses honestly | Explicit compatibility, label-independence, cost, feasibility and scope critiques |
| “We have to make a sphisticated planner work somehow cuz thats the whole point” | A working planner with measured choices is central | Early numerical/hybrid crossover experiments rather than waiting for perfect extraction |
| Purposeful/cherry-picked data is acceptable for showing the planner | Curated crossover workloads are authorized; identify them | Controlled selectivity/correlation cases and source-shaped simulations; no fabricated results or timing edits |
| “dont worry about the scope we can do it” | Do not repeatedly reduce scope just because the build is ambitious | Retained broad physical-method experiments; sequencing rather than an arbitrary smaller planner |
| Manual review should not hold work back; it can be convenient and simple | No waiting for human labels to proceed; never claim review happened when it did not | Source-bound Codex annotations, independent execution references, optional small crop/answer review packets |
| Preferred presentation: **Visual teaching dashboard**; standard accessibility | Preserve the explanatory interface and keyboard/mobile support | Actual plan pipelines, estimated/observed costs and source evidence |
| NL input, categories, exactly three initial examples, more examples on click | Avoid forcing users through technical dropdowns | One main question box; collapsed settings/example browser; details behind result tabs |
| Show route diversity and estimate appropriately; avoid one path dominating everything | Find meaningful regimes and audit choices, not artificial alternation | Route audits, held-out workloads, explicit dominance/missed-estimate reporting |
| Clean, sleek, navigable UI; remove clutter and “AI Junk” | Keep the default surface short and useful | Answer-first Results/Planner/Query details; removed repeated copy and decorative components |
| Finish ASAP; use stronger Voyager models if needed; stop repeated deep reevaluation of working pieces | Prioritize targeted fixes and integration; do not reopen frozen studies without cause | Stronger table translator, bounded final studies and delivery materials |
| Questions should be generic, without “Table N in paper X” | Locate source regions internally; table/figure references are optional constraints | Paper-level metadata resolution and successful generic WebArena/Agent-E probes |
| Latest status discussion: core project ready, broader vision incomplete | Be candid about remaining source quality | No claim that 131 tests or fast execution prove reliable research answering |
| Current request: make a structured agent handoff | Preserve intent, rationale, failures, status and next steps | This document; no new implementation/evaluation was requested by the handoff task |

Additional standing preferences: frequent substantive Git commits were requested; credentials stay private. Do not ask the same deadline/team/UI/manual-review questions again. No new architecture-blocking question is currently pending. Follow the session's delegation rules; mentioning a handoff to another agent is not itself a request to spawn agents.

## 4. Major implementation decisions and reasons

| Decision | Why it was made | Consequence / tradeoff |
| --- | --- | --- |
| Python 3.12, RocksDict, FAISS CPU, NumPy/SciPy/Pydantic | Practical access to real storage/vector libraries, validated contracts and measurable operators | This is an implementation study, not a new database kernel or distributed engine |
| Own the planner; use RocksDB/FAISS as components | Neither library supplies the required combined relational/evidence optimizer | Candidate enumeration, eligibility, work estimates and execution order are project code |
| Typed JSON queries before NL | Preserve query semantics and validate untrusted model output | Unsupported conditions must clarify/refuse rather than disappear |
| Canonical engine-v2 evidence schema | Units, precision, repeated/conflicting claims and experiment identity affect answer validity | More complexity than a flat numeric table, but auditable transformations |
| Reporting groups separate from comparison scopes | Source tables can mix model versions, budgets, evaluators and cited baselines | Source-local reports remain queryable; a global fair leaderboard is not assumed |
| Configuration-level semantic decisions | An architecture claim belongs to a particular method/configuration, not every row in its reporting paper | True/false/unknown and literal evidence links; many unknowns remain |
| Fixed semantic-policy exactness | Exact semijoin execution can be checked even when language-model interpretation is imperfect | “Exact under frozen policy” is not independent semantic truth |
| Eligibility before cost | A faster path that violates exactness or query meaning is not a valid alternative | ANN is excluded from exact requests unless a checked exhaustive variant qualifies |
| Calibrated nonnegative work models | Make estimates interpretable and grounded in actual operator work | Estimates still miss correlation, setup and small-query costs |
| Separate local execution from inference latency | Network/model time can dwarf millisecond database differences | Warm local speedups are not advertised as complete question-answer speedups |
| Purposeful mocks plus source-shaped tracks | Controlled regimes reveal why routes cross over; source-shaped data adds realistic fan-out/missingness | Findings apply to declared workload designs, not all scientific workloads |
| Genuine embeddings with exact-input deduplication | Avoid fake/random scale-out vectors while controlling inference cost | Duplicate descriptions still create ties; duplicate vectors are not independent relevance examples |
| Immutable, generation-bound indexes and models | Rebuilt graphs/data can invalidate results, caches or recall evidence | New changes need versioned artifacts; hash failures must not be bypassed |
| Separate extraction/translation/execution/QA evaluations | Correctness at one stage does not certify the next | Several distinct reports are necessary; negative end-to-end results remain visible |
| Add analytical operators separately | Support bounds, pages and exact differences without invalidating completed legacy studies | Their own calibration/eligibility; legacy caches do not automatically apply |
| Add C01–C03 source composition separately | Real questions need cross-column projection and literal row joins, not just one numeric column | New overhead calibration; no general composition speedup established |
| Metadata-only source translation | The translator should identify a computation, not see values and guess the answer/winner | Database execution reads measurements; membership/schema checks reject invalid selectors |
| Use a larger Voyager model for table translation | Complex row/column conditions and generic source selection warranted a stronger candidate | It helped some queries but remained slow/error-prone; it did not solve missing coverage |
| Preserve failed attempts and frozen tests | Avoid improving apparent results by removing failures or retuning against test answers | Historical losses and corrected measurement attempts remain part of the evidence |

The complete method boundaries are in [method-applicability.md](method-applicability.md). Do not generalize a narrow successful implementation into arbitrary SQL, semantic predicates or diagram understanding.

## 5. Architecture and implemented query routes

The broad flow is:

```text
PDFs -> Docling text/tables/layout + original PDF crops
     -> source-cell / PDF-word-grounded measurements and method evidence
     -> immutable canonical entities + observations
     -> RocksDB indexes + actual text/configuration embeddings in FAISS

Natural question -> bounded parser / validated Voyager interpretation
                 -> typed numerical, vector, hybrid, analytical or source-table query
                 -> eligibility -> estimated cost -> physical execution
                 -> source-linked result + planner/execution diagnostics
```

The live semantic result view returns matching passages. The offline `rag_answer` helper supplies synthesized answers for the text-QA evaluation. **Do not assume passage retrieval in the dashboard is already the same complete answering pipeline used by an offline baseline.**

### Physical families

| Family | Actual route |
| --- | --- |
| P01 | Full scope scan, fetch/filter, rank or aggregate |
| P02 | Selective metadata postings, fetch/filter, rank or aggregate |
| P03 | Ordered value scan with observation fetches and safe stopping where applicable |
| P04 | Ordered covering scan, checking covered conditions without full observation fetches |
| P05 | Metadata filter, exact FAISS subset search |
| P06 | Exact global vector prefix, metadata filtering and repeated expansion |
| P07 | HNSW candidate search under an approximate contract |
| P08 | IVFFlat with ID selection: partial probes approximate; checked exhaustive search can be exact |
| P09 | Metadata-first semantic configuration semijoin, then numeric ranking |
| P10 | Numeric score order, semantic configuration checks, safe stop |
| P11 | Compatible generation/policy-bound materialized numerical aggregates/roll-ups |
| P12 | Compatible complete numerical query-result cache |

P09/P10 include index nested-loop and hash-semijoin alternatives. P11/P12 availability, construction, saving and amortization are measured; they are not free wins.

The analytical extension provides thresholds, bounded ranking/aggregates, exact range pagination and same-scope differences through P01–P04 variants. Arithmetic uses exact rational/decimal inputs in code. Percentage points and relative percentage change remain distinct. Duplicate scalar operands require an explicit aggregate or refusal.

### Source composition and generic questions

| Shape | Work | Current purpose |
| --- | --- | --- |
| C01 `column_scans` | Read selected columns with native access, join literal source rows | Broad projection / column-axis ranking |
| C02 `row_probes` | Probe configuration postings for named source rows | Selective row/configuration lookup |
| C03 `rank_then_project` | Native ranking on one column, then fetch other cells for winning rows | Ranking plus late projection |

Source-table queries support select, row ranking, column ranking for one named row, and two literal-cell differences. Joins are source-local and preserve printed stars, model versions and conditions. General SQL joins/cross-paper entity resolution are not implemented.

Generic source resolution uses paper titles/IDs, captions, column meanings, row identities and membership metadata. Printed table numbers are resolved through captions when supplied; **Docling table index is not assumed to equal printed number minus one**. Questions asking about figures/charts or supported bounds/aggregates are not silently forced through source-table projection.

Verified generic probes:

- WebArena best machine SR: GPT-4 with CoT and no UA hint, **14.41 on the printed scale**, C03.
- Agent-E least-successful website: **Booking, 27.3 on the printed scale**, C01, preserving the recovered transposed layout and `Agent-E (text)` label.

These are curated live demonstrations, not general NL accuracy evidence. A generic WebVoyager human-evaluator comparison unnecessarily clarified; typed arithmetic separately yields the correct 19 percentage-point difference. Preserve that gap.

## 6. Data, models and tools actually used

### Current data layers

| Layer | Current state | Qualification |
| --- | --- | --- |
| Audited development fixture | Five pinned papers, 39 selected claims | Source-audited development reference; not automated ingestion or independent human gold |
| Real corpus | 100 pinned, hash-verified PDFs; all converted by Docling | Conversion/detection counts do not establish correct measurements |
| Text corpus | 18,153 actual chunks, 2,560 dimensions | Genuine embeddings; nearest-neighbor correctness is not source relevance |
| Automatic numeric corpus | 1,720 observations, 51 papers, 349 reporting groups | Incomplete source coverage; interpreted source-local claims |
| Automatic method links | 568 configurations: 35 true, 13 false, 520 unknown under decomposed-control policy | Not arbitrary property support; unknown is not false |
| Mocks | Connected controlled/source-shaped 50K observation tracks, nested scales and separate seeds | Fictional, deliberately designed distributions; not copied real results masquerading as papers |
| Source QA | 20 development + 40 evaluation questions | Questions/settings frozen; reference labels separate from inference |
| Source annotations | 21 tables including one auxiliary; 210 numeric values, 40 categorical cells; 12 figures and 28 selected chart reference values | Codex source annotations, not independently human-adjudicated gold |

Raw Docling counts were 916 tables, 835 pictures and 1,751 crops. Those are processing counts. Automatic numeric publication grew from a small pilot to 1,357 cell-linked claims, then to 1,720 with 363 source-word-grounded observations from six difficult development regions. Do not confuse these generations.

The early pilot papers were WebArena, VisualWebArena, SteP, Agent-E and AgentOccam. The broader corpus is mainly web/GUI/computer-use agent research with benchmark/architecture variations. It is not a random sample of all scientific literature.

### Models and infrastructure

| Role | Actual current/evaluated choice | Reason / limit |
| --- | --- | --- |
| Embeddings | Voyager `qwen3-embedding-4b`, 2,560 dimensions | Real corpus/configuration embeddings with resumable bounded batching and content caching |
| Text RAG evaluation | `qwen36-35b-a3b` | Existing shared text-answer adapter, temperature 0; references excluded |
| Source-table translation | `qwen35-397b-a17b` | Stronger text-only model; native JSON schema, temperature 0, reasoning disabled; not a vision model |
| Source role/method interpretation | Includes `gemma4-31b-it` | Literal source fields, word/cell grounding and evidence checks constrain outputs |
| Chart vision comparisons | `qwen3-vl-32b`, `gemma4-31b-it` | Same-image bounded extraction comparisons; weak accuracy and truncations retained |
| Local chart baseline | `google/deplot`, revision `6e76d62430da16986be3426bae32301fb9115397` | Executed locally, separately from FAISS process to avoid runtime conflict |

ASU Voyager was accessed through its connected MCP documentation and authenticated catalog/API. The user authorized Chrome computer use for catalog inspection; this happened during initial research. Portal/API lists differed, so actual requests, dimensions and response support were tested. The gateway is OpenAI-compatible at `https://openai.rc.asu.edu/v1`; a library/API style does not mean these were OpenAI model calls.

Private configuration names: `VOYAGER_API_KEY`, `VOYAGER_BASE_URL`, optional `OPENROUTER_API_KEY`. Actual values stay in `.env`. `.env.example` contains placeholders. Never copy credentials into the handoff, browser, logs, prompts or Git. OpenRouter was available but is not credited for Voyager results. No Slurm/HPC batch allocation or distributed deployment is part of the implementation.

### Proposal reference tools: precise status

- **Docling:** actually used for all 100 PDFs.
- **PyMuPDF:** actual page words, geometry, crop rendering and original-source checks.
- **FAISS/RocksDB:** actual execution/storage, not placeholders.
- **ChartQA:** six bounded auxiliary development cases using official labels; separate from scientific charts.
- **DePlot:** actual local baseline, including scientific development/final figures.
- **AxCell:** cell-role/result-identity/provenance concepts adopted; full original pipeline not reproduced.
- **ACORN:** related-work/workload inspiration for filtered-vector selectivity/correlation; algorithm not reproduced.
- **Diagrams:** bounded figure/architecture descriptions with explicit failures; no general diagram-to-graph engine or trusted numeric extraction from arbitrary diagrams.

## 7. Failed approaches, repairs and unresolved failures

This section distinguishes **fixed defects** from **known limitations retained in the results**. It is not a claim that every early attempt is reproduced here; follow the linked records for exact artifacts.

| Attempt / problem | What happened | Route taken and present status |
| --- | --- | --- |
| Treat raw Docling numeric tokens as complete measurements | Merged cells, missing configuration fields and damaged transposed grids lost meanings/rows. A number on the right page did not establish the right claim. | Retained raw outputs/rejects. Added source-cell roles and then immutable full-page PDF-word IDs, geometric membership and compact semantic-role interpretation. The six-region recovery added 363 observations; it did not repair all 100 papers. [Grounding](results/pdf-table-grounding-development-v1.md), [publication](results/geometric-source-publication-v1.md). |
| Have a vision/model return a whole repaired table grid | Difficult layouts caused structural errors, invalid token/cell references, repeated-header confusion and failures. An early grounding ledger accepted 75 candidates across only three of six regions. | Moved measurement reading to source-grounded geometry and bounded role outputs, preserving failed candidate ledgers. Source IDs/row fields and units remain explicit. |
| Assume equal reporting location means fair experiment | Baselines can differ in tasks, evaluator, model, budget and provenance. | Split reporting and comparison scopes; refuse unsupported pooling. Unknown settings remain unknown. |
| Let a paper's architecture apply to all reported baselines | This incorrectly inherits the proposing method's capabilities for other configurations. | Literal configuration attribution, evidence sentence IDs and separate attribution checks; 520/568 method decisions remain unknown rather than guessed. |
| One giant RocksDB statistics record | A roughly 23.5 MB statistics value caused repeated decompression/read amplification in tiny entity lookups. Increasing cache capacity to 128 MiB did not fix it. | Store per-group statistics keys; retain an explicit layout marker and legacy reader. A calibration key lookup changed from about 2.05 ms to 0.0013 ms with the original 8 MiB cache. This is a diagnostic, not a universal speedup. [Details](results/statistics-layout.md). |
| Raw float32 FAISS scores define stable exact ordering | Flat and exhaustive IVF ordered bit-identical duplicate vectors differently due to about 6e-8 reduction differences. Initial calibration failed. | Canonical ordered float64 reranking over stored float32 vectors plus conservative boundary guards and stable IDs; preserved failed calibration, restarted before held-out evaluation. [Repair](results/vector-scoring-repair.md). |
| ANN timing/quality fitted on the same probe identities | Early development evidence did not provide a held-out quality check. | Disjoint calibration probes, then the later frozen authored-text/template study. A calibration-mean recall target still does not guarantee each question. [Split](results/ann-calibration-split.md), [final study](results/vector-evaluation-v1.md). |
| Reuse timing included independent SQL checking | The first reuse attempt accidentally charged reference/check work to selected-query latency. | Preserve attempt/source/model; fix timing boundary and add slow-checker regression; rerun calibration/fit/evaluation with original requests. Disclose that the reused test set was not a new untouched set. [Reuse report](results/reuse-evaluation-v1.md). |
| Load FAISS and local DePlot/PyTorch indirectly in one chart process | Importing an atomic JSON helper pulled in FAISS, triggering an OpenMP duplicate-runtime crash. | Use a standard-library-only writer and isolate chart processes; no unsafe duplicate-runtime override. Preserve the partial attempt. [Failure](results/scientific-chart-development-attempt1.md). |
| Full-table chart extraction with a 512-token output | Dense figures truncate; panels, series, colors and unequal endpoints get confused. ChartQA development was Qwen 3/6, Gemma 1/6, DePlot 0/6. | Kept bounded adapters and common downstream reasoner for honest comparison. Final scientific outcomes remain weak; no general chart fix has been implemented. |
| Correct transcription guarantees correct chart QA | Gemma transcribed WebRouter's 62.7 median but the common reasoner selected the wrong 65.9 annotation. | Report transcription/selected-target/full-question failures separately. Do not count correct numbers somewhere in a table as a correct answer. [Final charts](results/scientific-chart-final-v1.md). |
| One broad optional-field query schema was enough | Nested `$defs` resolution, meaningless rank fields on differences, row IDs used as rank columns, transposed orientation and human-evaluator/agent confusion caused failures. | Root-level definitions, operation-specific schema variants, row-column memberships, machine-agent population semantics and post-output validation, developed before final QA freeze. Some intent failures remain. |
| Users must identify exact source tables | Early composition only intercepted explicit “Table N” requests. | Added paper-level caption/header/row resolution after Anish's correction. Two generic probes work; broader coverage is not established. |
| A larger language model solves source answering | Qwen 397B could still over-clarify or misinterpret metadata; missing source data cannot be recovered from catalog IDs. | Keep model-specific provenance and failures. Final structured dispatch recovered fewer QA targets than text RAG. Stronger model selection is not an accuracy certificate. |
| Structured dispatch improves every text-RAG answer | It refused two hybrid questions the text baseline could answer (WebPilot/WebRouter). Only one final question reached source-table execution. | Retain negative final result. Better mixed-evidence retrieval/fallback is recommended future work, not an implemented fix. |
| Numerical source projection satisfies a semantic evidence question | The final AgentHER-MJ-X case returned the correct 26.5 value but guessed the judging property from its name and omitted requested method evidence. | Count full target as failed. Add a focused production-server routing guard and regression test; preserve frozen predictions. No fresh held-out accuracy claim for that post-evaluation guard. |
| A cost planner should beat every fixed/rule path | Small queries pay selection overhead; a simple rule beats some source-shaped workloads; a warm fixed cache can win. | Report those losses. Do not change timings/routes or force every method to win. Source composition calibration also does not prove a QA speedup. |
| An adaptive switch demonstrates an organically selected bad plan | One controlled example deliberately starts ordered P03, switches, and is still slower than direct P02; the cost planner already prefers P02. | Label as a forced recovery demonstration, charge sunk/switch work, never present it as a natural planner win. [Numerical report](results/planner-evaluation-v1.md). |
| A feature-rich planner dashboard should show everything immediately | The user found the interface cluttered and overly technical. Query-mode/result-navigation state also needed separation. | One NL box; exactly three initial examples; Results/Planner/Query details tabs; collapsed settings, metadata and diagnostics; answer survives tab changes without another query. [UI cleanup](results/ui-cleanup-v1.md). |

## 8. Measured results and their limits

These are existing results, **not measurements rerun for this handoff**.

### Physical planning

| Study | Existing evidence | Important result / limitation |
| --- | --- | --- |
| [Numerical/hybrid](results/planner-evaluation-v1.md) | 1,276 calibration + 1,276 evaluation requests; 72,519 checked physical executions across the study | At 50K, best-fixed/planner totals: controlled numerical 3.73x, hybrid 1.87x; source-shaped numerical 2.67x, hybrid 4.54x. Simple rule wins some source-shaped cases; small-data losses remain. |
| [Authored-text vectors](results/vector-evaluation-v1.md) | 144 calibration + 288 evaluation requests; 18,720 checked executions across the study | Real-paper exact k=5 choices: P05 24, P06 8, exhaustive P08 8; total 45.57 ms planner vs 87.86 ms fixed. IVF underselected; an 80%-recall case remains under a 90%-calibration-mean contract. |
| [Numerical reuse](results/reuse-evaluation-v1.md) | 154 calibration + 154 evaluation queries, four reuse states; 47,960 lifecycle checks | P11/P12 actually selected when suitable. Always-warm fixed P12 can beat the planner; construction often does not amortize for cheap extrema. |
| [Analytical extension](results/analytical-evaluation-v1.md) | 192 calibration + 192 evaluation requests; 1,892 SQL/decimal checks plus 4,608 timed executions | All selected evaluation paths within 10% of fastest execution. Controlled total about 1.53x faster than fixed P04; selection overhead reverses benefit on smaller/source-shaped strata. |
| [Source composition](results/source-table-composition-v1.md) | 24 development queries, three repetitions, 168 runs; applicable shapes agree | Fits additional join/projection costs only. Live C01/C03 examples are not held-out composition performance proof. |

Workloads deliberately expose crossovers. Times are local warm CPU measurements with stated planning, evidence and maintenance boundaries. Payload-byte counters are not measured physical disk I/O. Repetitions are not independent source-quality examples. Do not pool favorable strata into a universal speedup claim.

### End-to-end source QA: main unresolved weakness

Forty evaluation questions, following twenty development questions:

| Category | Questions | Text-only RAG targets recovered | Structured-dispatch targets recovered |
| --- | ---: | ---: | ---: |
| Numerical | 12 | 1 | 1 |
| Method explanation | 8 | 6 | 6 |
| Method property + measurement | 6 | 2 | 0 |
| Chart questions with text input only | 8 | 0 | 0 |
| Unsupported requests | 6 | 6 | 6 |
| **Total** | **40** | **15** | **13** |

Both totals include six safe refusals. On the 34 answerable questions, the results are **9/34** and **7/34**. Thirty-nine prediction records completed; one validation failure remains failed. This is **target recovery**, not complete-answer faithfulness or independently human-verified accuracy.

“Structured dispatch” here means the frozen offline runner's source-table translation/composition attempt and fallback policy, not a general multimodal agent or every live UI path. Only one final question reached typed source composition; fixed/simple/cost alternatives agreed on numeric cells but all failed its semantic requirement. **No source-QA latency advantage was established.**

The production method-evidence guard was added after this evaluation. It is regression-tested, but these scores do not measure the patched live dispatcher. Do not relabel the frozen outputs as if the guard improved them.

### Scientific chart evaluation

Same eight evaluation figure crops, same downstream reasoner:

| Adapter | Selected value(s) correct | Complete question correct |
| --- | ---: | ---: |
| Qwen3-VL32B | 3/8 | 1/8 |
| Gemma4-31B | 4/8 | 3/8 |
| DePlot | 2/8 | 2/8 |

One figure is a separately identified boxplot; seven are simple bar/line figures. Selected-target success does not certify the whole transcription. Exact printed annotations and approximate readings use different predeclared criteria/tolerances. Original-source annotations were Codex-reviewed, not independently human-adjudicated.

### Code and delivery checks

At the last implementation delivery: **131 tests passed**, Ruff and JavaScript syntax passed, desktop/mobile generic-query browser checks passed, and no private credential values were found in candidate tracked files. The interface initially showed exactly three examples and fit 390-pixel mobile width without document overflow.

A fresh isolated physical rebuild recreated automatic/50K mock RocksDB stores and the full 18,153 x 2,560 Flat/metadata index from saved canonical inputs/embeddings; checked 24 native answers, three neighbor comparisons and source composition; no network calls. It was not a fresh PDF download/extraction or ANN retraining. [Evidence](results/isolated-rebuild-v1.json).

## 9. Current capability status

| Capability | Current status |
| --- | --- |
| Real RocksDB/FAISS execution and measured planner | Working; the strongest project contribution |
| Several cost-selected paths under different conditions | Working; repeated identical queries are not artificially rotated |
| 100-PDF collection, Docling processing and genuine text embeddings | Complete for the pinned corpus |
| 50K connected mocks and frozen physical studies | Complete for the declared tracks |
| Numeric structured evidence across all 100 papers | **Incomplete:** only 51 currently contribute numeric observations |
| Source-local numeric ranking/projection and exact typed arithmetic | Working under supported contracts; extraction truth/completeness separate |
| Generic NL questions without table numbers | Working for bounded examples; broader resolution remains incomplete |
| Exact filtered vector retrieval | Working over stored embeddings; not guaranteed relevance |
| Supported hybrid policy execution | Working; narrow policy and many unknown source labels |
| Arbitrary semantic property + numeric ranking | **Not implemented/reliable** |
| General text/table/chart answer synthesis | **Not finished** |
| General live chart QA | **Not implemented as a dependable capability:** offline adapters are evaluated |
| Cross-paper scientifically fair leaderboard | **Not inferred** from benchmark names/tables; compatibility must be established |
| Whole-query semantic/hybrid cache | **Not implemented**; configuration predicate reuse is different |
| Analytical P11/P12 reuse, bounded hybrid aggregation/Boolean SQL | **Unsupported** in current contracts |
| Natural-language, clean teaching dashboard | Working; preserve current simplicity and detailed optional planner views |
| Final current reports, figures, demo and saved-input replay | Delivered locally; large data are not included in a bare Git checkout |
| Independent human source-quality gold | **Not available**; optional review did not block delivery |

No human answer/approval is presently blocking work. The unresolved problems are implementation coverage and source reasoning, not a pending review packet.

## 10. Code, artifacts and operating instructions

### Code map

Paths below are relative to the repository root.

| Area | Main files |
| --- | --- |
| Canonical contracts/storage | `src/evidence_planner/models.py`, `storage.py`, `readonly_store.py` |
| Numerical operators/costs | `executor.py`, `planner.py` |
| Unified/vector/hybrid execution | `engine.py`, `vectors.py`, `vector_metadata.py`, `hybrid.py` |
| Numerical reuse | `reuse.py`, `reuse_planner.py` |
| Bounds, ranges, differences | `analytical_contracts.py`, `analytical_access.py`, `analytical_statistics.py`, `analytical_planner.py`, `analytical_language.py` |
| Source composition | `source_table_contracts.py`, `source_table_catalog.py`, `source_table_planner.py`, `source_table_runtime.py` |
| PDF/source processing | `ingestion.py`, `corpus_linking.py`, `table_linking.py`, `pdf_tokens.py`, `geometric_tables.py`, `grid_roles.py`, `grid_publication.py` |
| Methods and source labels | `method_links.py`, `method_policy_runtime.py` |
| Inference and language | `provider.py`, `natural.py`, `language.py`, `text_indexing.py` |
| Charts and descriptions | `charts.py`, `figures.py` |
| API and UI | `server.py`, `web/index.html`, `web/app.js`, `web/style.css` |
| Source QA separation/verification | `source_qa.py`, `source_references.py`, `source_answers.py` |

Except for the first row's full paths, module names in this table live under `src/evidence_planner/`.

### Canonical runtime inputs

Prefer descriptors over guessing the newest generation from directory names:

```text
artifacts/automatic-corpus.json
  dataset: data/generated/automatic-corpus-2cb14f7a3408beb0.json
  index:   data/indexes/automatic-corpus-2cb14f7a3408beb0
  1,720 observations / 51 papers / 349 groups

artifacts/semantic-corpus.json
  index: data/indexes/corpus-text-acc5cf848e3c7873
  model: qwen3-embedding-4b / dimension: 2560 / count: 18153

Dashboard fixture: data/indexes/pilot-v2
Dashboard mock:    data/indexes/mock-v2-911

artifacts/evaluation/v1/          numerical/hybrid study
artifacts/evaluation/vector-v1/   authored-text vector study
artifacts/evaluation/reuse-v1/    numerical reuse study
artifacts/source-table-calibration-v1/{workloads,samples,model}.json
artifacts/source-qa-final-v1/{development-initial,development,evaluation}.json
artifacts/scientific-chart-final-v1.json

data/qa/source-qa-v1/questions.json
data/qa/source-qa-v1/scoring/{tasks,answer-references,table-references,chart-references}.json

docs/evaluation/                  frozen protocols/workloads/model descriptions
docs/results/                     durable summaries and case reviews
```

Analytical artifacts are resolved by `AnalyticalPlanner.from_artifacts`; consult its code and [analytical report](results/analytical-evaluation-v1.md) instead of inventing a path. Runtime hashes bind implementation, data, native coefficients, workloads/samples and relevant ANN files. Source composition's catalog generation is `36a584022c39481a461bfb163e55efe27aaecab435277dc5babccecc3273da71`.

**Freeze warning:** many physical modules are hashed by completed calibration/evaluation loaders. Even formatting them can invalidate activation. Preserve existing experiments. For a necessary change, version the method/model/run and use appropriate new confirmation workloads; do not disable verification or silently update an old result's hashes.

### Environment and API

Use `.venv/bin/python` (Python 3.12) or the locked uv environment. Core run:

```sh
uv sync --locked --all-extras
uv run evidence serve --warm-ann
```

App: [http://127.0.0.1:8765/](http://127.0.0.1:8765/). A process was observed listening there during this handoff's read-only inspection; do not assume the PID/session will survive another agent/environment.

Endpoints: `GET /api/catalog`, `POST /api/interpret`, `POST /api/embed`, `POST /api/run`, `POST /api/table-run`, and source crops through `GET /api/crop`. Credentials stay server-side. Interpretation/embedding may call Voyager. Query execution diagnostics separately show planning/execution/evidence work and optional alternatives.

**RocksDB process caution:** the server holds writable observation-store handles for numerical reuse/cache state. Do not open a second writable Store on those live paths. Use `ReadOnlyStore` for concurrent inspections. Before a necessary restart, inspect `lsof -nP -iTCP:8765 -sTCP:LISTEN` and verify the process command. New builds/studies should use distinct generation paths or isolated temporary stores.

### Verify without starting new inference studies

Use only what is needed for the task; these are available commands, not a request to rerun everything:

```sh
.venv/bin/python scripts/verify_delivery.py
.venv/bin/python scripts/verify_source_references.py
.venv/bin/python scripts/verify_source_answers.py

# Regenerate summaries from saved predictions; no model calls:
.venv/bin/python scripts/summarize_source_qa.py
.venv/bin/python scripts/summarize_scientific_charts.py

# Actual isolated physical rebuild from saved inputs, when needed:
.venv/bin/python scripts/verify_rebuild.py

# Appropriate code-change checks:
.venv/bin/pytest -q
.venv/bin/ruff check src tests scripts
node --check src/evidence_planner/web/app.js
```

The final prediction runners resume compatible complete reports; read [replay/rebuild instructions](replay-and-rebuild.md) before invoking them. Do not run them merely to confirm a documented result again. The final source-QA runner needs the local server catalog even when resuming.

Large PDFs, extracted data, generated datasets, indexes, inference caches and raw artifacts are mostly **Git-ignored**. The workspace has them; a bare clone does not. Preserve the local data directories and `artifacts/`, or reconstruct them from pinned manifests/caches. `delivery-manifest.json` records saved-input/code/document hashes; it is not a backup archive. Documentation/cleanup updates refresh that manifest's inventory, without changing benchmark measurements. See [the cleanup record](cleanup.md) for removed files and relocated historical inputs.

## 11. Source-specific caveats

These cases have already been investigated. Preserve their meaning rather than reopening them casually:

- SteP's 804-task context and WebArena's 812-task population are not automatically identical.
- Agent-E reports WebVoyager results; they must not be silently treated as WebArena measurements.
- Agent-E's printed overall table value 73.1 and narrative 73.2 remain distinct source claims, not silently averaged.
- A printed `.33` with explicit ratio normalization becomes 33 percent, not a substituted nearby 33.5 result. Where the scale is unresolved, preserve the printed number instead of inferring percent/ratio from magnitude.
- WebVoyager human-evaluated results (59.1 vs 40.1, 19 percentage points) remain separate from starred automatic-evaluator variants. Human evaluator does not mean human agent.
- HTML-T5++ varies by training size: the caption-highlighted best 95.2 at 282K episodes versus 85.6 gives 9.6 points; do not erase the condition.
- PLAN-AND-ACT Table 3 includes different backbones (45.7 and 48.15); do not report an unconditional single value.
- WebRouter's Arxiv accuracies are not equal: routerDC 69.6 / $0.24, WebRouter 87.0 / $0.14. Average-row values 82.3 / $0.12 answer a different question.
- WebSight's actual bar is **Browserable**; one frozen question misspells it **Browsertable**. The source reading/reference remains approximately 90.
- *Why Generate a Click?* has a **blue 8B** square cascade and **orange 4B** circle cascade. One frozen question intentionally retains a mistaken blue-4B/orange-cache premise; correct it rather than following it into the wrong series.
- Response-length chart endpoints occur at different Step coordinates; a rectangular extracted table can invent an unobserved continuation.

Scoring references are for evaluation only. Do not feed their values, answer text, source-region labels or question categories into inference and then claim independent answering accuracy.

## 12. Recommended continuation

The current handoff request does not authorize a new large evaluation by itself. If Anish asks the next agent to continue implementation, the best next work is **source coverage and combined evidence answering**, not another round of planner algorithms.

### Priority 1: diagnose and improve useful coverage

Use saved error cases first. Distinguish:

1. Requested measurement absent from the canonical index.
2. Present, but source/table/condition selection failed.
3. Correct measurement retrieved, but semantic evidence/citation absent.
4. Correct evidence present, but reasoning/answer formatting failed.

Then address one concrete bottleneck. A plausible next architecture is retrieval over text **and** table/caption/configuration metadata, followed by typed measurement access and a source-supported answer. This is a recommendation, **not implemented general mixed-evidence RAG**. Preserve condition/unit checks and avoid a refusal that discards useful already-retrieved evidence.

### Priority 2: preserve generic input and improve method attribution

The user should not have to identify a table number or learn extraction IDs. Resolve paper/method/benchmark context internally; ask one plain-language benchmark/metric question only when truly ambiguous. For property-plus-number questions, establish the property from method evidence before executing the numeric semijoin. A method name or paper title is not sufficient evidence.

The post-evaluation server guard prevents one known class of dropped semantic requirement. It is a narrow safety check, not a finished property interpreter. Consider meaningful partial answers with explicit missing evidence, rather than either guessing or unnecessary total refusal.

### Priority 3: improve charts only with a bounded purpose

If chart work resumes, a question-aware point/series extractor with explicit axes, panel/legend identities, endpoint coordinates and deterministic downstream arithmetic is a candidate improvement over indiscriminate 512-token full-table transcription. It has not been implemented/evaluated as a general replacement. Use a genuinely image-capable model; Qwen 397B's successful text/schema endpoint is not a vision endpoint.

Do not conduct another broad model sweep without a concrete failure it will resolve. A better model cannot recreate missing evidence, and correct transcription still needs correct selection/arithmetic.

### Priority 4: confirm improvements on fresh tasks

The final 40 source questions and eight chart figures have now been inspected. They are useful regression/diagnostic cases, **not an untouched new test set for future tuning**. Keep the old protocols/results intact; create a versioned development change and fresh confirmation tasks before claiming better accuracy. Keep input conditions, target recovery, citation support, extraction, semantic labels and physical costs separate.

Optimize repeated planning overhead only when it becomes the actual task/bottleneck. Preserve current physical-study evidence and use fresh confirmation for changes. Do not spend days reevaluating working code simply because another agent took over.

### Working style to preserve

- Keep Anish updated briefly; prefer concrete progress over repeated planning/permission questions.
- No need to ask again about one-person implementation, deadline, UI choice, generic NL input or optional review.
- Use stronger Voyager models when justified by actual failures, while accounting for latency and cache replay.
- Preserve user/concurrent edits and commit substantive milestones.
- Keep the interface clean; detailed backend visuals belong behind optional views.
- Never manufacture route diversity, source values, independent labels, benchmark compatibility or speedups.

## 13. Milestone history and handoff verification

Selected implementation commits, useful for finding rationale/diffs:

| Commit | Milestone |
| --- | --- |
| `19b9fcd` | Preserved proposal, pilot references and agreed plan |
| `1c6235c` | RocksDB numerical planner, calibrated crossover benchmark and Docling ingestion |
| `10dd592` | Real-paper FAISS, hybrid semijoins, RAG and chart comparisons |
| `59637a5` | Engine-v2 units, conflicts and immutable generations |
| `a57482e` | Unified planner and full-corpus text index |
| `68ae0b7` | Natural-language default interface |
| `6f2a0e1` | Fixed monolithic statistics read amplification |
| `17b2ab8` | Published held-out numerical/hybrid results and runtime costs |
| `69b4e99` / `b64725c` | Stable vector scoring repair and frozen vector study |
| `e2edc55` / `61ab0bf` / `78245eb` | Reuse timing repair, refit and published lifecycle study |
| `750bbbf` | Source-grounded table recovery and condition/unit preservation |
| `1888d9e` | Separate costed analytical extension |
| `54a6fc8` / `ba15294` | Configuration source policies and complete source-answer references |
| `da28ff0` / `0803866` | Chart development comparison and twenty text-RAG development questions |
| `61e696c` | Source-table composition and generic paper-level questions |
| `48cb601` | Final source/chart evaluations, report, demo and replay delivery |

For this handoff, the repository documents, relevant code paths, descriptors and milestone history were inspected. The external Q&A PDF still exists at its recorded path, and the local server was observed listening. **No extraction, model inference, timing study or full test suite was rerun to write this document.** The 131-test result and performance/accuracy numbers above refer to their recorded implementation delivery. Local Markdown links and manifest consistency are documentation checks only.

The handoff intentionally preserves both the substantial working planner and the disappointing source-QA results. The next agent should build on the former and address the latter without pretending either result is stronger than the evidence.
