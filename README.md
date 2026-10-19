# Evidence Planner

**CSE 510 database implementation project:** a cost-based query engine over **RocksDB and FAISS** for research-paper tables, charts, figures, and text. Users ask natural-language questions; the engine resolves the evidence, compiles executable operations, estimates alternative access paths, and returns an answer with source evidence and a planner trace.

The database contribution is the separation between **finding relevant evidence**, **executing exact operations over structured values**, and **explaining the result**. An LLM interprets the request and can write prose, while database code performs numerical filtering, grouping, ranking, and arithmetic. Both source interpretation and answer synthesis can still fail.

The [original proposal](Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf) describes the motivation. The current implementation grew from a 15-paper ingestion pilot into a published **100-paper corpus**, preserving the pilot records. There is no custom public query language: the interface is natural language, with internal typed query programs.

## Current snapshot

Latest consolidated results: **October 19, 2026**, [full report](docs/overall-results.md) · [machine-readable results](docs/results/overall-results-v1.json).

| Item | Current state |
| --- | --- |
| Real corpus | 100 papers; 251,514 canonical records; 15,094 text passages |
| Real FAISS index | 22,621 genuine 2,560-dimensional embeddings |
| Numerical evidence | 28,001 measurement candidates; 7,852 executable numeric index entries across 1,191 groups |
| Mock datasets | Separate 1K, 10K, 25K, and 50K measurement generations |
| Active QA collection | 283 questions: 257 non-chart questions plus 26 final chart questions |
| Complete-answer accuracy | **232/283 = 82.0%**; 13 partial, 9 wrong, 29 unanswered |
| Fresh isolated planner audit | **20/24 exactly fastest**; **22/24 within 20% of fastest** |
| Query-time model | DeepSeek through OpenRouter, pinned to inference.net |
| Status | Ingestion, storage, querying, planner, and dashboard are implemented; answer accuracy remains below the desired 90% |

Record counts measure stored data, not extraction correctness. The QA collection is development evidence, and the chart questions are deliberately curated. See [evaluation qualifications](#evaluation-qualifications-and-remaining-limitations).

## Contents

- [Run locally](#run-locally)
- [Architecture](#architecture)
- [Ingestion: from PDF to searchable evidence](#ingestion-from-pdf-to-searchable-evidence)
- [Storage and evidence schema](#storage-and-evidence-schema)
- [Query execution](#query-execution)
- [Physical routes and observed usage](#physical-routes-and-observed-usage)
- [Cost estimator](#cost-estimator)
- [Mock datasets](#mock-datasets)
- [Results](#results)
- [Reproduction and verification](#reproduction-and-verification)
- [Code and document map](#code-and-document-map)

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The populated engine requires the local published data and artifacts; Git does not bundle the large databases, PDFs, embeddings, or raw inference outputs.

```sh
uv sync --locked --all-extras
uv run evidence serve
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/), or use the same engine from the CLI:

```sh
uv run evidence ask "How does ShowUI select useful visual tokens from a screenshot?"
uv run evidence ask "How does WALT discover and construct reusable tools?" --json
```

`--json` exposes the execution trace. The dashboard accepts natural-language input, shows three examples initially, and provides Results, Planner, and Query details views. Source crops and citations help explain the answer; planner views expose candidate routes, estimates, and observed work.

The default engine resolves `artifacts/revamp/active.json`, which currently selects `data/revamp/corpus-v1/searchable.json`. Use an explicit descriptor to open a separate dataset:

```sh
uv run evidence serve --port 8766 --descriptor data/revamp/mock-attributes-5101/50000/searchable.json
```

Fresh model calls require private `.env` values named in [.env.example](.env.example): `VOYAGER_API_KEY`, `VOYAGER_BASE_URL`, and `OPENROUTER_API_KEY`. Credentials stay on the server. Content caches can replay earlier calls, so repeating a query is not necessarily a fresh inference measurement.

The old engine remains available through legacy commands; its P01–P12 experiments and datasets are historical. They are not extra routes in the active planner described here.

## Architecture

Ingestion runs ahead of querying. It produces immutable source-linked evidence and search representations. The query service opens a verified generation, builds/loads native access structures and statistics, and uses the same resources for the CLI and dashboard.

```mermaid
flowchart TB
    subgraph Offline[Offline ingestion and publication]
        PDF["Pinned research PDFs"] --> Layout["Docling layout and table detection"]
        Layout --> Source["Original words, text spans, regions and crops"]
        Source --> Interpret["Table and figure interpretation"]
        Interpret --> Validate["Source grounding, units, ownership and validation"]
        Validate --> Records["Canonical evidence records"]
        Records --> Reps["Typed search representations and embeddings"]
    end
    Records --> Rocks["RocksDB: evidence, links and indexes"]
    Reps --> Faiss["FAISS: exact semantic vector search"]
    Source --> Files["Local PDFs, layouts and image crops"]
    subgraph Online[Online query service]
        User["Natural-language question"] --> Catalog["Bounded catalog retrieval and source selection"]
        Catalog --> Program["Typed logical operations"]
        Program --> Optimizer["Eligibility checks and cost estimator"]
        Optimizer --> Execute["Selected physical routes"]
        Execute --> Packet["Source-bound evidence and exact results"]
        Packet --> Answer["Numeric rendering or model synthesis and checks"]
        Answer --> UI["Answer, citations and planner trace"]
    end
    Catalog <--> Faiss
    Execute <--> Rocks
    Execute <--> Faiss
    Files --> Packet
```

**RocksDB is the evidence store and numerical access layer. FAISS is the semantic access layer.** SQLite is used only as an independent mock-test oracle, not as a production query backend.

### Model roles

| Stage | Model/tool | Responsibility |
| --- | --- | --- |
| Initial PDF conversion | Docling, with TableFormer/table-layout processing | Detect document structure, text, tables, pictures, and provenance; optional OCR is a separate setting |
| Table ingestion | Voyager `qwen36-27b` | Interpret layout and select original source-word IDs for headers, rows, and cells |
| Figure/chart metadata ingestion | Voyager `gemma4-31b-it` | Identify panels, axes, series, diagram components, and source-supported descriptions |
| Sampled chart-point ingestion | Voyager `qwen36-27b` | Propose bounded point observations, subject to axis/geometry checks |
| Document and query embeddings | Voyager `qwen3-embedding-4b` | Produce compatible 2,560-dimensional vectors |
| Query interpretation, prose, chart reading, and answer review | `deepseek/deepseek-v4.1-flash-1017:nitro`, OpenRouter provider `inference-net/fp8` | Current query-time model roles; no Gemma/Qwen query-time model cascade |

Ingestion has bounded attempts and a service-health fallback through `FastProvider`. Saved artifacts preserve the models/providers actually used when created. Changing today's query provider does not retroactively re-extract the corpus. Docling's normal conversion pipeline is not a general-purpose conversational LLM call.

Proposal references such as ChartQA, DePlot, and AxCell informed the investigation; they are not all active production dependencies. The implemented pipeline is described above rather than assuming every proposed component shipped.

## Ingestion: from PDF to searchable evidence

Ingestion is **question-independent**: evaluation questions and expected answers do not select which cells to extract or supply missing facts.

| Step | What happens | Saved output |
| --- | --- | --- |
| 1. Pin inputs | Preserve paper/version IDs, PDFs, and hashes from the corpus manifest | Source inventory and input bindings |
| 2. Parse layout | Docling converts the PDF into structured document content; PyMuPDF renders source crops | `document.json`, Markdown, region inventory, images, and coordinate transforms |
| 3. Build source packs | Recover reading order, section paths, PDF words, anchors, and text-to-region links | Traceable source text, region context, and source packs |
| 4. Interpret tables | A VLM describes the visual grid using supplied word IDs; code reconstructs literal cell content | Rows, hierarchical columns, configurations, cells, contexts, and measurement candidates |
| 5. Interpret visuals | Extract chart metadata and diagram structure; sample supported chart points where possible | Panels, axes, series, points, figure nodes/edges, and qualified descriptions |
| 6. Validate and normalize | Check structure, word ownership, geometry, units, source declarations, and cross-record links | Accepted evidence, unresolved candidates, partial outputs, and quarantine ledgers |
| 7. Build representations | Produce bounded passage, table-row, chart-series, and figure search documents; embed them | Canonical JSONL, search records, embedding arrays and provenance |
| 8. Publish | Build RocksDB/FAISS, verify identities and source/vector links, then activate a ready generation | Generation manifest, ready marker, searchable descriptor, active pointer |

### Tables: preserve the numbers and their meaning

The VLM selects **original PDF-word IDs** instead of freely transcribing numerical scalars. Code reconstructs the printed token from those words and checks the proposed grid against source geometry. This reduces invented or reformatted numbers, but a model can still assign a real number to the wrong row, header, or condition.

The ingestion representation retains:

- Row labels and configurations, including backbone, planning, memory, or other source-defined fields.
- Multi-level headers, repeated blocks, merged labels, baseline/human rows, and missing-value markers.
- Metric, unit, direction, benchmark, evaluator, and protocol when supported by the source.
- Original numerical tokens, exact decimal strings, uncertainty annotations, and source anchors.

Units are resolved from supported header paths, captions, and source definitions. A number's magnitude does not establish its unit. Missing, unreadable, unreported, and unextracted values remain distinct; none automatically means zero. Reporting a baseline in a paper does not give that baseline the paper's proposed method properties.

Only eligible printed values enter exact numerical execution. Unknown/conflicting units, ambiguous ownership, and incomplete populations can block a calculation. This is why **28,001 measurement candidates do not equal 28,001 executable numeric entries**.

### Charts, graphs, and other figures

Charts retain panel/axis/legend structure and qualified observations. Diagram records retain named components and supported relationships. A crop, caption, or guessed curve is not converted automatically into a complete numerical table.

Sampled visual coordinates remain approximate and are excluded from exact numerical execution. A limited native bar-geometry stage also stores qualitative relationships; it is not a general-purpose digitizer for every chart.

At query time the engine can revisit **up to two relevant source images**. Thus ingestion metadata helps find and contextualize a chart, while current pixels can help answer a qualitative question. Small bars, ambiguous legends, overlapping curves, or weak crops can still defeat interpretation.

### Text chunks: source passages, not generated paper summaries

The adapter follows Docling reading order and preserves section hierarchy. Eligible body paragraphs and captions become literal passages; page furniture, bibliography text, headings themselves, footnotes, region-internal non-caption text, and unsupported geometry are excluded from default passage retrieval.

Paragraphs are split using a deterministic **384-unit budget with up to 48 units of overlap**. These are lexical/UTF-8 budget estimates, not exact tokenizer counts. Search representations are additionally bounded using a 512-unit budget with 32-unit overlap when needed. Text is split rather than silently shortened into LLM summaries.

Each passage retains its source paragraph, character span, section path, anchors, and region links. Links distinguish explicit figure/table references, captions, and ambiguous nearby context. Spatial proximity alone does not establish that a paragraph explains a result.

For explanations, query-time retrieval can fuse vector passages with literal lexical spans within the selected papers, bounded to 12 spans / 12,000 characters. Original source text is treated as data, including any quoted prompts in a paper.

## Storage and evidence schema

The schema is a graph of typed records rather than one flat score table. A simplified relationship view is:

```mermaid
flowchart LR
    Paper["Paper"] --> Region["Table or figure region"]
    Paper --> Passage["Passage and source text"]
    Region --> Anchor["PDF page, rectangle and crop"]
    Region --> Row["Row and configuration"]
    Row --> Cell["Cell"]
    Cell --> Measure["Measurement"]
    Measure --> Metric["Metric and unit"]
    Measure --> Context["Benchmark and conditions"]
    Region --> Panel["Panel, axis and series"]
    Panel --> Point["Approximate chart point"]
    Region --> Diagram["Figure nodes and edges"]
    Passage -. "source links" .-> Region
    Row --> Attribute["Capability declaration and membership"]
```

Canonical records use an envelope containing `id`, `kind`, `paper_id`, `parent_ids`, `anchor_ids`, and typed `data`. Source paths, hashes, and provenance remain attached through the relevant records.

| Layer | Stored content | Query role |
| --- | --- | --- |
| Canonical RocksDB | Papers, source pages/words, anchors, regions, sections, passages, cells, configurations, metrics, measurements, chart/figure structures, attributes, and links | Retrieve complete evidence and follow ownership/provenance |
| RocksDB postings and relations | Membership by kind, paper, parent, and region; bidirectional evidence links | Filter and join without scanning the entire source store |
| Native auxiliary RocksDB index | Source-column postings and Decimal covering/ordered entries, bound to generation and implementation | Exact numerical access and ordered retrieval |
| FAISS and vector metadata | Embeddings of passages, table-row descriptions, chart-series context, and figure descriptions; IDs pointing back to canonical records | Semantic discovery and source-linked retrieval |
| Filesystem artifacts | Original PDFs, Docling outputs, PNG crops/panel views, canonical JSONL, model outputs, embedding arrays, and manifests | Rendering, replay, audit, and rebuilding |

Images are local files referenced by source records; their pixels are not stored as ordinary text embeddings. A vector can represent a table row or chart description, but exact table numbers and full metadata remain available in RocksDB. The index does not require one vector per scalar measurement.

The current FAISS routes use exact vector search. Historical ANN/reuse experiments are preserved separately. Exact vector ranking means exact nearest neighbors for the chosen embeddings and scope, not guaranteed scientific relevance.

Publication checks record links, file hashes, vector mappings, and embedding compatibility. A generation's ready marker and descriptor prevent opening a half-published store. Query embeddings must match the published document embedding contract and a repeated numerical compatibility anchor. Changing schemas or embedding models requires a compatible new generation, not mixing old and new vectors.

## Query execution

```mermaid
flowchart TD
    Q["Natural-language question"] --> C["Retrieve bounded catalog candidates"]
    C --> S["Resolve papers, regions, intent and source population"]
    S --> L["Compile typed numerical or retrieval operations"]
    L --> M["Split bounded multi-paper requests if needed"]
    M --> E["Check route eligibility and predict local cost"]
    E --> P["Execute cheapest eligible physical route per operation"]
    P --> R["Materialize values, source spans and links"]
    R --> V{"Needs chart pixels?"}
    V -->|Yes| I["Read relevant source crops with DeepSeek"]
    V -->|No| A["Render exact numerical result or synthesize prose"]
    I --> A
    A --> G["Citation, numeric, scope and semantic checks"]
    G --> O["Answer or qualified rejection, with evidence and timings"]
```

### 1. Retrieve a catalog, then interpret the question

The **query catalog** is a compact description of available papers, regions, headers, labels, and executable attributes. It is schema/source-discovery context, not the entire paper corpus in a model prompt.

A local BM25 metadata index supplies candidates. Existing evidence vectors can also nominate regions and papers; that semantic nomination uses the planner's P05/P06 alternatives. Paper names, captions, headers, row labels, and source links help resolve the intended reporting source.

The initial shortlist is at most **12 regions**. If another pass is needed, expansion is governed by required scope and an actual **24,000-byte metadata budget**, not a fixed assumption that 24 regions cover every query. Table continuation families stay together. A region is a detected table/picture source unit; it can contain several panels or many cells.

Population checks distinguish a source shortlist from a complete numerical population. Whole-paper/corpus arithmetic cannot silently claim completeness over only the retrieved top candidates. Relevant source passages can also be retrieved for compilation; the LLM does not learn the schema solely from the user's question.

### 2. Compile logical operations

DeepSeek chooses the intent and source scope. Numerical requests become typed selections, filters, grouping keys, and operations; independent typed interpretations are checked for agreement. Disagreement can produce a clarification rather than an answer.

Supported numerical operations include lookup, MIN/MAX, top-k, COUNT, SUM, mean, DISTINCT/count-distinct, differences, percentage-point and relative changes, ratios, row comparisons, and grouping. Capability predicates use source-owned declarations/memberships, with unknown membership kept separate from true and false.

Semantic requests retrieve explanations or visual evidence. Hybrid requests retrieve semantic evidence and join it to linked measurements. These are logical choices; the estimator subsequently chooses among equivalent physical implementations.

### 3. Estimate and execute each physical operation

The planner derives eligible routes and work features, predicts local execution cost, and selects the lowest estimate. Different stages of one question can use different routes. Catalog nomination itself can already have executed a planned vector lookup before the final answer operations.

Database arithmetic uses Decimal/rational representations. Means retain contributing counts and exact rational information with a separate display representation. Missingness, unit conflicts, and source-completeness guards remain part of execution.

### 4. Assemble and check the answer

Exact numerical answers can be rendered deterministically from database results. Prose answers use source-span-bound DeepSeek synthesis and semantic review. Chart answers additionally use the stored crop, source context, and ingestion metadata; DeepSeek performs reading, writing, and image-aware review as separate roles/calls when required.

Checks constrain citations, numerical claims, requested conditions, and source support. A second call to the same model family is a review stage, not independent human verification. Rejection and clarification are visible outcomes and remain counted as unanswered when a valid answer was expected.

### Worked example

> “What is the total cost across the four construction stages in AutoWebWorld's stage-cost breakdown?”

1. Retrieve AutoWebWorld's relevant catalog region and source context.
2. Compile a SUM over the four stage-cost rows with the supported currency unit; preserve the requested population.
3. Compare eligible `N_SCAN`, `N_POST`, and `N_ORDER` estimates. The chosen route depends on current inputs/model costs; this example does not force a route.
4. Fetch eligible values and compute the exact total in database code.
5. Return the total, source rows/citations, and predicted/observed route work.

For a chart question such as “On which ToolQA categories does BAGEL perform worse than zero-shot despite a higher overall average?”, the logical request instead retrieves chart evidence, reads the selected image, and produces a checked qualitative comparison.

### Cross-paper requests

One natural-language question can trigger several per-paper database operations. Execution is bounded to six logical operations rather than an unrestricted agent loop. Separate per-paper results are supported; cross-paper rank, SUM, and mean require explicit compatible benchmark, metric, unit, population, protocol, and evaluation declarations. Unknown conditions do not count as matching conditions, and already aggregated witnesses cannot simply be averaged again.

This capability is implemented but weak in the current end-to-end QA: only **1/5 cross-paper questions was fully correct**, with three partial and one wrong.

## Physical routes and observed usage

There are **nine active physical candidates across three logical families**. A numerical query compares its three numerical alternatives; a semantic query compares P05/P06; a hybrid query compares four retrieval-plus-join combinations. Every question does not compare all nine interchangeably.

Latest run: **439 returned answer-plan steps + 204 auxiliary catalog/compiler invocations = 643 DB dispatches**. One question can produce several steps; 18 questions had no returned answer execution steps, although some still performed catalog/source discovery.

| Route | Method | Answer steps | Auxiliary lookups | Total |
| --- | --- | ---: | ---: | ---: |
| `N_SCAN` | Scan canonical source records and apply the exact selection | 0 | 0 | 0 |
| `N_POST` | Read source-column postings, then filter/compute | 35 | 0 | 35 |
| `N_ORDER` | Use the Decimal covering/ordered index for eligible columns | 29 | 0 | 29 |
| `P05` | Filter metadata first, then exact FAISS subset search | 372 | 130 | 502 |
| `P06` | Exact global FAISS search, then metadata filtering | 1 | 74 | 75 |
| `P05_POST` | Subset search, then source-posting measurement join | 2 | 0 | 2 |
| `P05_SCAN` | Subset search, then measurement scan join | 0 | 0 | 0 |
| `P06_POST` | Global search/filter, then source-posting measurement join | 0 | 0 | 0 |
| `P06_SCAN` | Global search/filter, then measurement scan join | 0 | 0 | 0 |

`N_ORDER` requires supported indexed numerical selections, numeric count mode, and an eligible operation; it is not restricted to MAX. Metadata selectivity, requested hits, result materialization, and join work can change the relative costs of vector strategies.

Actual examples: `N_POST` handles WebPilot configuration counts and ICAL means; `N_ORDER` handles AdaPlanner score lookup and CC-Net minima; `P05` handles DOM-Q-NET explanations and chart evidence; `P06` answered the LATS/Agent-Pro VRL-Bench exclusion question; `P05_POST` was used for CER and SkillWeaver performance explanations. A route being selected does not mean the final answer was correct.

P05 accounts for **84.7% of answer steps** and **78.1% of all dispatches**. P06 is used mainly during source discovery. The workload is largely paper-scoped explanation/caption retrieval, so the distribution is skewed. Routes are not rotated to satisfy a quota.

A separate deliberately curated **30-probe physical demonstration** chooses `N_POST`, `N_ORDER`, `P05`, `P06`, `P05_POST`, and `P06_POST` five times each. Those are precompiled operator probes selected after timing, not a balanced natural-language QA result. See [demonstration evidence](docs/results/planner-demonstration-v1.json) and the [full question-to-route ledger](docs/overall-results.md#full-question-to-route-ledger).

## Cost estimator

The deployed estimator is an **Extra Trees regressor on log local latency**, with route-specific post-idle calibration. Its features include route/operation identity, selected sources and rows, eligible vector counts/dimensions, filters, requested hits, metadata work, join fan-out, source bytes, and result materialization.

It predicts **operator + evidence materialization + result assembly time in milliseconds**. It excludes model/network time, query interpretation/compilation, embedding requests, planner overhead, and response serialization. Choosing the fastest DB path cannot guarantee a correct source interpretation or a fast overall answer when inference dominates.

The saved training used **458 training, 101 tuning, and 57 held-out physical operations**, with multiple eligible route observations per operation and paper-level splitting. Separate post-idle factors used 27 training observations. Answer correctness and expected answers are not estimator targets.

Activation binds the cost model to the generation, code/features, and runtime environment, including FAISS thread count. An incompatible generation can use analytical work estimates; those must not be presented as measured milliseconds.

Prediction factor is `max(predicted/observed, observed/predicted)`: **1× is perfect**. Fastest-route accuracy asks a different question: did the selected route actually beat the eligible alternatives? “Within 20%” means the chosen execution took at most 1.2 times the fastest alternative.

## Mock datasets

Mocks provide **controlled operator truth and scaling workloads**. They let us vary dataset size, filters, grouping, missingness, and access paths without pretending synthetic scores are real scientific findings.

### What is generated

The seeded generator uses the same canonical publication schema as real evidence. Each fictional study contains:

- **199 configurations × five metrics = 995 table measurement candidates**: success, latency, cost, steps, and attempt count.
- Five approximate points in a generated sample-size curve, bringing the total to **1,000 measurements per study**.
- Configuration fields for method, backbone, planning, and memory; domains such as shopping, travel, coding, research, forms, social, and navigation.
- Related rows, cells, source-word records, contexts, anchors, passages, chart structures, and source links, explicitly marked synthetic.
- Correlated outcomes, nonuniform ranges, tied values, missing entries, and deliberate unit conflicts.
- A later attribute overlay with explicit known matches/nonmatches; unknown field values do not become false membership assertions.

For seed **5101**, the published scales are:

| Measurements | Fictional studies | Canonical records | Capability memberships | Genuine vectors |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1 | 4,626 | 1,047 | 204 |
| 10,000 | 10 | 46,260 | 10,470 | 2,040 |
| 25,000 | 25 | 115,650 | 26,175 | 5,100 |
| **50,000** | **50** | **231,300** | **52,350** | **10,200** |

A separate 1K generation with seed 9111 provides additional independent-seed operator checks.

### Example configuration

This is a condensed view of the generator's actual `Fictional study 0` / `Agent-000` configuration at seed 5101; the canonical store splits it into linked records.

| Field | Generated value |
| --- | --- |
| Domain | shopping |
| Backbone | Cedar-7B |
| Planning / memory | hierarchical / none |
| Success | 45.79% |
| Latency | 3216 ms, with an intentional unit-conflict flag |
| Cost | USD 0.032 |
| Steps / attempts | 10 / 2 |

A natural-language request could be: **“In fictional study 0, what is the maximum success rate among configurations with hierarchical planning?”** The engine resolves the success metric, applies the source-local planning membership, compares numerical routes, and executes MAX. The conflicting latency entry does not become an eligible exact latency fact merely because it contains a number.

### What goes into each database

RocksDB stores all generated canonical evidence, exact/missing/conflicted values, configurations, links, and memberships. FAISS stores genuine Qwen embeddings of generated semantic representations, not random vectors or one vector for every scalar.

The 50K mock's **10,200 vectors** comprise **9,950 table-row representations, 150 passages, 50 chart-series representations, and 50 figure descriptions**. A row representation can cover several metrics. Synthetic anchors/chart structures do not represent VLM parsing of real PDFs, and the mock is not a rendered-chart comprehension benchmark.

Descriptors live under `data/revamp/mock-attributes-5101/<scale>/searchable.json`; each descriptor points to its immutable generation's RocksDB, FAISS, and saved records. Real and mock corpora are opened separately. `evaluation-truth.json` is scoring-only and is not supplied to the runtime/model.

### How mocks are tested

The published mock checks construct typed logical operations and compare database outputs to separate SQLite queries and exact rational arithmetic. They cover MAX, means, grouping, numeric/missing counts, thresholds, capability filters, and equivalent-route signatures. This isolates database correctness from natural-language interpretation.

These are **not 50,000 natural-language questions**. The attribute study recorded 14 targeted oracle cases, including two representative cases at 50K and six small-suite cases on an independent 1K seed. Passing these checks establishes those operations on those generated cases; it does not establish real-paper extraction quality or broad natural-language accuracy. Saved studies are linked from [mock/unit results](docs/results/units-and-mock-attributes-v2.json).

## Results

The [overall report](docs/overall-results.md) is the detailed source for these tables and includes all 283 question-to-route mappings, individual failures, measurement protocols, and preserved historical comparisons.

### Answer quality by category

The 257 non-chart questions were refreshed once with the current engine and DeepSeek/inference.net. The 26 chart results come from the matching-code final chart run. A reporting tracker fault was repaired and only tracker-caused failed attempts rerun; valid completed answers and original failed attempts were preserved. No production changes or answer-quality retries were made for that report.

| Category | Questions | Complete | Partial | Wrong | Unanswered | Complete accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Numerical | 60 | 47 | 1 | 3 | 9 | **78.3%** |
| Methods / explanations | 90 | 69 | 7 | 3 | 11 | **76.7%** |
| Figure captions / context | 76 | 76 | 0 | 0 | 0 | **100.0%** |
| Charts / visual evidence | 26 | 23 | 1 | 2 | 0 | **88.5%** |
| Cross-paper / multi-source | 5 | 1 | 3 | 1 | 0 | **20.0%** |
| Mixed pilot controls | 26 | 16 | 1 | 0 | 9 | **61.5%** |
| **Overall** | **283** | **232** | **13** | **9** | **29** | **82.0%** |

**Complete** covers the requested content correctly. **Partial** contains useful correct content with a missing requested element or localized error. **Wrong** contains a material incorrect answer. **Unanswered** includes compiler blocks, rejected answers, and errors producing no usable answer. Partials do not count as fully correct. There were no correct-refusal or unassessed grades in this latest run.

The 257 non-chart questions consist of 231 corpus questions—60 numerical, 90 methods, 76 figure-context, and five multi-source—plus 26 mixed pilot controls. Corpus references include source-bound automatic development annotations and independent numerical arithmetic, with invalid drafts retained separately. Figure-context questions often ask what a caption or explanation says; their 100% is not a chart-reading score.

The final chart set retains **all 26 questions**, including its failures. Intended source charts were supplied for **26/26**; 23 answers were complete, one partial, and two wrong. Remaining chart mistakes included axis-endpoint wording, confusing the requested real-world category with a simulator, and legend/series identity. The set was curated using earlier outcomes, so 88.5% is a demo/development result, not an unbiased 100-paper chart benchmark.

### Answer-route distribution by category

These counts cover the **439 answer steps**, excluding auxiliary catalog/compiler lookups.

| Category | N_POST | N_ORDER | P05 | P06 | P05_POST |
| --- | ---: | ---: | ---: | ---: | ---: |
| Numerical | 25 | 24 | 4 | 0 | 0 |
| Methods / explanations | 0 | 0 | 160 | 1 | 2 |
| Figure captions / context | 0 | 0 | 153 | 0 | 0 |
| Charts | 0 | 0 | 32 | 0 | 0 |
| Cross-paper | 4 | 3 | 3 | 0 | 0 |
| Mixed pilot | 6 | 2 | 20 | 0 | 0 |
| **Total** | **35** | **29** | **372** | **1** | **2** |

### Estimator: current-run prediction error

All 439 returned answer steps have predictions and observations. Non-chart timings include three concurrent read-only workers, so this table measures loaded/concurrent behavior; it cannot reveal whether unexecuted alternatives were faster. Auxiliary lookups lack separate raw execution timing and are excluded.

| Category | Timed steps | Median prediction factor | P95 factor | Within 2× |
| --- | ---: | ---: | ---: | ---: |
| Numerical | 53 | 1.63× | 4.21× | 35/53 — 66.0% |
| Methods | 163 | 1.54× | 5.05× | 123/163 — 75.5% |
| Captions/context | 153 | 1.82× | 4.94× | 92/153 — 60.1% |
| Charts | 32 | 1.15× | 2.10× | 28/32 — 87.5% |
| Cross-paper | 10 | 2.30× | 5.15× | 4/10 — 40.0% |
| Mixed pilot | 28 | 1.38× | 4.03× | 23/28 — 82.1% |
| **Overall** | **439** | **1.63×** | **4.77×** | **305/439 — 69.5%** |

### Estimator: isolated alternative-route audit

After inference stopped, four executable questions per category were selected using operation shape and stable hashes, without selecting for answer grades or timing outcomes. The audit includes captured catalog/source-nomination operations as well as answer operations. Each eligible alternative was timed twice in reverse orders, with one second idle outside timers. No training or forced production routing was performed.

| Category | Audited operations | Exactly fastest | Within 20% of fastest | Median prediction factor |
| --- | ---: | ---: | ---: | ---: |
| Numerical | 4 | 3/4 | 3/4 | 1.10× |
| Methods | 4 | 4/4 | 4/4 | 1.92× |
| Captions/context | 4 | 4/4 | 4/4 | 1.18× |
| Charts | 4 | 4/4 | 4/4 | 1.08× |
| Cross-paper | 4 | 2/4 | 3/4 | 1.36× |
| Mixed pilot | 4 | 3/4 | 4/4 | 1.16× |
| **Overall** | **24** | **20/24 — 83.3%** | **22/24 — 91.7%** | **1.16×** |

Alternative outputs agreed in **24/24 cases**, and 22/24 selected-route predictions were within 2×. The four fastest-route misses chose N_POST where N_ORDER measured faster; their absolute execution differences were roughly 0.4–1.7 ms. This is a small current development audit, not a full-workload held-out guarantee.

The larger saved studies use the same compatible physical runtime/model bindings but earlier compiled workloads:

| Saved study | Operations | Exactly fastest | Within 20% | Median prediction factor |
| --- | ---: | ---: | ---: | ---: |
| Warm full workload, includes train/tune | 397 | 384/397 — 96.7% | 391/397 — 98.5% | 1.07× |
| Warm held-out QA | 57 | 53/57 — 93.0% | 54/57 — 94.7% | 1.09× |
| Held-out post-idle | 37 | 34/37 — 91.9% | 34/37 — 91.9% | 1.17× |

The post-idle study had little multi-source coverage and no final-chart stratum. Warm full-workload results are not held-out production accuracy. Timing estimates remain sensitive to CPU/cache/idle state, and planning overhead can exceed execution on tiny requests. [Detailed estimator evidence](docs/results/estimator-refresh-v1.json) · [post-idle study](docs/results/estimator-state-v1.json).

### Latency and model cost

| Category | Median end-to-end seconds | Median returned DB-step total, ms | Known answer-model cost for category, USD |
| --- | ---: | ---: | ---: |
| Numerical | 3.22 | 2.9 | 0.1040 |
| Methods | 3.80 | 12.6 | 0.1601 |
| Captions/context | 3.69 | 7.5 | 0.1398 |
| Charts | 6.65 | 11.2 | 0.0367 |
| Cross-paper | 9.43 | 6.9 | 0.0307 |
| Mixed pilot | 4.01 | 11.4 | 0.0724 |

Known answer-call cost was **USD 0.5438 across 1,028 calls**, approximately **USD 0.00192 per question**. Automatic assessment cost another **USD 0.0575**. Totals exclude ingestion, embeddings, question creation, coding-agent work, and interrupted/setup attempts. Chart cost belongs to the reused chart run; no calls in the final-answer subtotal lack reported cost.

Most user-facing time is model interpretation, compilation, chart reading, or synthesis rather than local DB execution. Non-chart latency was measured during a three-worker batch; chart latency was measured serially. These are descriptive measurements, not a controlled single-user speed benchmark.

### Historical text-only RAG comparison

The preserved baseline uses lexical/vector passage fusion over the same corpus, up to 20 spans / 28,000 characters, followed by one DeepSeek answer call. It does not execute structured cell operations or inspect source images. It is not a full-PDF multimodal baseline.

| Category | Historical engine strict success | Historical text-only RAG strict success |
| --- | ---: | ---: |
| Numerical | 53/60 — 88.3% | 7/60 — 11.7% |
| Methods | 72/90 — 80.0% | 84/90 — 93.3% |
| Captions/context | 72/76 — 94.7% | 75/76 — 98.7% |
| Cross-paper | 1/5 — 20.0% | 0/5 — 0.0% |
| Mixed pilot | 20/26 — 76.9% | 7/26 — 26.9% |
| **Overall** | **218/257 — 84.8%** | **173/257 — 67.3%** |

Historical median latency was **7.47 s engine vs 3.22 s RAG**; known answer-call cost was **USD 0.8216 vs USD 0.0570**, with one missing baseline cost entry. That study used earlier settings/provider and grading. It is not a fresh matched comparison against the current 82.0% collection, and there is no matched text-only baseline for the final 26 curated charts. Historical strict success includes justified expected refusals.

The evidence supports a numerical-query benefit over this passage-only baseline, while plain explanation/caption retrieval was already strong for text RAG. It does not establish universal speed, cost, or answer-quality superiority. [Historical paired results](docs/results/corpus-text-rag-v2.json).

### Evaluation qualifications and remaining limitations

- **Below target:** 82.0% complete answers is below the desired 90%. Cross-paper requests and mixed pilot controls are particularly weak.
- **Source/compiler errors:** choosing the wrong paper/table, incorrect metric/population interpretation, and independent typed-program disagreement can produce wrong answers or blocks before useful execution.
- **Incomplete extraction:** unit, ownership, context, and table-coverage uncertainty remain. Verified storage does not certify complete or correct PDF interpretation.
- **Visual errors:** intended charts can be retrieved correctly while legends, categories, small bars, or axis endpoints are interpreted incorrectly.
- **Review is fallible:** non-chart labels are automatic development assessments; chart labels are Codex image review, not independent human gold. Runtime semantic review also uses the same model family as synthesis.
- **Reference issues remain visible:** the reviewer flagged a population inconsistency for `CORPUS-CROSS-3`; its recorded partial grade and assessment are retained rather than silently rewriting the reference.
- **Limited generalization claims:** question sources are known development papers, several questions are source-specific/formulaic, and chart selection used prior outcomes. Scores are not an unseen-paper benchmark.
- **Skewed routing:** four physical routes were not chosen in the latest natural-language run. A curated route demonstration is separate from natural workload distribution.
- **Timing scope:** local cost prediction, fastest-route selection, source relevance, extraction accuracy, and complete-answer correctness measure different things.

## Reproduction and verification

### Read saved results first

[Overall report](docs/overall-results.md), [JSON aggregation](docs/results/overall-results-v1.json), [final chart set](data/revamp/corpus-v1/qa/chart-demo-v1.json), and [chart assessment](docs/results/curated-chart-v1.json) are the primary current evaluation entry points. The root README summarizes them; older checkpoint documents retain historical claims and scopes.

The populated runtime requires the published descriptor/generation, original source bindings, embedding arrays, native indexes/model artifacts, and relevant `data/revamp/` / `artifacts/revamp/` files. A fresh code checkout must restore those or reconstruct the relevant stages. The [replay/rebuild guide](docs/replay-and-rebuild.md) includes historical pilot instructions; use the current active descriptor above when distinguishing them from the 100-paper corpus.

### Ingestion entry points

`collect_corpus.py` and `extract_corpus.py` handle pinned collection and Docling conversion. The corpus-expansion driver below expects the saved local extraction inputs and retained pilot base; it is not a standalone bootstrap of the entire project from an empty checkout.

```sh
uv run python scripts/ingest_corpus.py prepare
uv run python scripts/ingest_corpus.py ingest --workers 6
uv run python scripts/ingest_corpus.py publish --activate
```

These stages may call external models/embeddings. Saved attempts and phase ledgers make the pipeline resumable; an incomplete ingestion cannot be published through the all-stage driver. Publication verifies source/vector/generation integrity before activation. Question generation and evaluation are separate optional `qa` / `evaluate` phases, not ingestion inputs. See [corpus rollout](docs/corpus-rollout.md) and [script guide](scripts/README.md).

### Mock construction and oracle checks

The aligned generator creates the base evidence and genuine embeddings; the attribute overlay adds memberships without replacing those vectors.

```sh
uv run python scripts/build_revamp_mocks.py --seed 5101 --scales 1000 10000 25000 50000 --embed
uv run python scripts/overlay_mock_attributes.py --seed 5101 --scales 1000 10000 25000 50000
```

`check_revamp_mocks.py` checks base typed numerical operators; `check_attribute_mocks.py` checks the attribute-overlay descriptors against separate SQLite truth. Read saved reports before rerunning. These scripts write reports, and binding-sensitive/frozen generations must remain preserved.

### Overall QA and estimator report

The reporting workflow is:

```sh
uv run python scripts/run_overall_qa.py
uv run python scripts/audit_overall_estimator.py
uv run python scripts/report_overall_results.py
```

The first command performs/resumes paid inference for the 257 non-chart questions. The second requires completed QA and runs an offline, stratified physical audit. The third aggregates saved outcomes with the matching-code final chart results. Frozen manifests reject incompatible reuse; changed production/data/models need a new versioned run rather than overwriting the existing one. The chart runner is `scripts/rerun_chart_review.py`.

For code edits, run focused tests relevant to the changed behavior and lint:

```sh
uv run ruff check src tests scripts
uv run pytest tests/test_revamp_native.py
```

The test command is an example for numerical-operator changes; choose the relevant focused suite for other components. This README update does not rerun model inference or claim a new accuracy/performance result.

## Code and document map

| Path | Responsibility |
| --- | --- |
| `src/evidence_planner/ingestion.py` | Docling conversion and original-PDF crops |
| `src/evidence_planner/revamp/source_adapter.py` | Source packs, reading order, chunking, anchors, and region links |
| `revamp/table_extraction.py`, `reliable_tables.py` | Source-word-grounded table interpretation and checks |
| `revamp/figure_extraction.py`, `chart_answering.py` | Offline figure/chart extraction and online image reading |
| `revamp/representations.py`, `corpus_publication.py` | Canonical records, search representations, corpus publication |
| `revamp/store.py`, `ordered_store.py`, `native_index.py` | RocksDB access/builders, ordered keys, and native indexes |
| `src/evidence_planner/vectors.py` | FAISS vectors and vector metadata |
| `revamp/catalog_retrieval.py`, `scope_selection.py`, `source_context.py` | Catalog discovery, source scope, and passage context |
| `revamp/grounded_query.py`, `grounded_runtime.py` | Typed compilation, runtime orchestration, and route selection |
| `revamp/native_ops.py`, `analytical.py`, `semantic_ops.py`, `multi_source.py` | Numerical/retrieval operations, joins, and bounded composition |
| `revamp/native_costs.py`, `cost_features.py`, `cost_regression.py` | Work features, estimator activation, and predictions |
| `revamp/synthesis.py`, `semantic_review.py`, `fast_provider.py` | Answer rendering/synthesis, review, and query provider |
| `revamp/mock_evidence.py`, `mock_attributes.py` | Seeded synthetic evidence and source-local memberships |
| `revamp/web/` | Dashboard assets |
| `scripts/`, `tests/` | Stage/evaluation entry points and focused code/contract tests |
| `data/` | Pinned inputs, scoring references, descriptors, and local generated databases |
| `artifacts/` | Local raw runs, model artifacts, audits, and preserved failures; Git-ignored |
| `docs/`, `Proposal/` | Reports, design history, handoff, and original proposal |

Paths beginning `revamp/` in this table are relative to `src/evidence_planner/`.

Continue with the [overall results](docs/overall-results.md), [implementation status](docs/implementation-status.md), [agent handoff](docs/AGENT_HANDOFF.md), [documentation index](docs/README.md), and [script index](scripts/README.md). The original [revamp plan](docs/revamp-plan.md) explains the staged design; its early pilot counts are historical.
