# Evidence Planner

**CSE 510 database implementation project:** a cost-based query engine over **RocksDB and FAISS** for research-paper tables, charts, figures, and text. Users ask natural-language questions; the engine resolves the evidence, compiles executable operations, estimates alternative access paths, and returns an answer with source evidence and a planner trace.

The database contribution is the separation between **finding relevant evidence**, **executing exact operations over structured values**, and **explaining the result**. An LLM interprets the request and can write prose, while database code performs numerical filtering, grouping, ranking, and arithmetic. Both source interpretation and answer synthesis can still fail.

The [original proposal](Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf) describes the motivation. The current implementation grew from a 15-paper ingestion pilot into a published **100-paper corpus**, preserving the pilot records. There is no custom public query language: the interface is natural language, with internal typed query programs.

## Current snapshot

Results recorded **October 19, 2026**: [full evaluation report](docs/results/accuracy-routing-v2.md) · [machine-readable results](docs/results/accuracy-routing-v2.json). Answer scores below describe this run. Estimator results come from the separate [local route replay](docs/results/estimator-choice-v2.md); no new answer-model inference was run for that update.

| Item | Current state |
| --- | --- |
| Real corpus | 100 papers; 251,514 canonical records; 15,094 text passages |
| Real FAISS index | 22,621 genuine 2,560-dimensional embeddings |
| Numerical evidence | 28,001 measurement candidates; 7,852 executable numeric index entries across 1,191 groups |
| Mock datasets | Separate 1K, 10K, 25K, and 50K measurement generations |
| Active QA collection | 295 questions: 283 core + 12 discovery/linked-evidence; a 50-question curated subset for demonstrations |
| Complete-answer accuracy | **255/295 = 86.4%** overall vs **178/295 = 60.3%** text-only RAG; numerical **57/60 = 95%** |
| Curated demonstration | **46/50 = 92%** complete; a subset of the full collection |
| Estimator replay | 670 successful QA DB operations; median prediction mismatch **1.11×**; **650/670 (97.0%)** within 2× |
| Route choice in local replay | **635/670 (94.8%)** fastest; **652/670 (97.3%)** within 20%. Route ordering is retained; improved timing calibration does not increase this score |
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

## Architecture

Ingestion runs ahead of querying. It produces immutable source-linked evidence and search representations. The query service opens a verified generation, builds/loads native access structures and statistics, and uses the same resources for the CLI and dashboard.

```mermaid
flowchart TB
    subgraph Ingestion["1. Ingest papers"]
        direction LR
        PDF["Research PDFs"] --> Parse["Parse + interpret<br/>Docling, Qwen, Gemma"]
        Parse --> Publish["Validate + publish"]
    end
    subgraph Storage["2. Store evidence"]
        direction LR
        Rocks["RocksDB<br/>Facts, text, links + indexes"]
        Faiss["FAISS<br/>Semantic vectors"]
        Files["Source files<br/>PDFs + image crops"]
        Rocks ~~~ Faiss ~~~ Files
    end
    subgraph Online["3. Answer questions"]
        direction LR
        Question["Natural-language question"] --> Engine["Cost-based query engine"]
        Engine --> Answer["Answer + citations<br/>Planner trace"]
    end
    Ingestion --> Storage
    Storage --> Online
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

The FAISS routes use exact vector search: exact nearest neighbors for the chosen embeddings and scope, not guaranteed scientific relevance.

Publication checks record links, file hashes, vector mappings, and embedding compatibility. A generation's ready marker and descriptor prevent opening a half-published store. Query embeddings must match the published document embedding contract and a repeated numerical compatibility anchor. Changing schemas or embedding models requires a compatible new generation, not mixing old and new vectors.

## Query execution

```mermaid
flowchart LR
    Q["Ask a question"] --> Find["Find sources"]
    Find --> Compile["Compile<br/>operations"]
    Compile --> Plan["Estimate +<br/>choose route"]
    Plan --> Run["Execute<br/>in DB"]
    Run --> Answer["Check +<br/>answer"]
```

**Find:** retrieve catalog entries and source context. **Compile:** turn the request into typed operations. **Plan:** compare eligible routes by estimated DB time. **Execute:** retrieve evidence or calculate exact results. **Answer:** read source images when needed, then return a checked answer, citations, and timings.

One question can produce several operations; the planner chooses a route for each. The stages below explain the details.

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

This capability is implemented but weak in the current end-to-end QA: **0/5 cross-paper questions were fully correct**, with three partial and two wrong in the latest pass.

## Physical routes and observed usage

Nine physical candidates cover numerical (three), semantic (two), and semantic-plus-measurement-join (four) families. Only eligible alternatives for the same logical operation compete. No route quotas or random rotation are applied.

In the saved natural-language answer evaluation, across 295 questions: **460 returned answer steps plus 211 auxiliary catalog/compiler invocations = 671 DB dispatches**. Counts are operations, not questions.

| Route | Method | Answer steps | Auxiliary | All dispatches |
| --- | --- | --- | --- | --- |
| N_SCAN | Canonical source scan | 0 | 0 | 0 |
| N_POST | Column postings | 46 | 0 | 46 |
| N_ORDER | Decimal covering/ordered index | 32 | 0 | 32 |
| P05 | Metadata filter then exact subset FAISS | 369 | 109 | 478 |
| P06 | Global exact FAISS then metadata filter | 2 | 102 | 104 |
| P05_POST | Subset search plus posting join | 5 | 0 | 5 |
| P05_SCAN | Subset search plus scan join | 0 | 0 | 0 |
| P06_POST | Global search/filter plus posting join | 6 | 0 | 6 |
| P06_SCAN | Global search/filter plus scan join | 0 | 0 | 0 |

Six answer routes were selected. The scan alternatives remain useful correctness/reference implementations but were not cheapest here. `N_ORDER` supports eligible numeric columns and operations beyond extrema. All paths preserve the same stored-evidence/result contract; choosing a path does not establish that the LLM chose the right scientific source.

**The full workload is skewed:** P05 accounts for **369/460 answer steps (80.2%)**. Most questions are scoped explanations/captions. This run does not establish whether every P05 choice was fastest; that requires timing the alternatives.

For demonstration, the [50-question natural-language showcase](data/revamp/corpus-v1/qa/planner-showcase-v2.json) was selected by intent strata and stable ID hash before outcomes. It includes numerical, method, caption, chart, discovery and linked-evidence requests. It runs through the ordinary compiler and optimizer.

| Route | Showcase answer steps | Showcase all dispatches |
| --- | --- | --- |
| N_POST | 7 | 7 |
| N_ORDER | 12 | 12 |
| P05 | 41 | 51 |
| P06 | 0 | 17 |
| P05_POST | 2 | 2 |
| P06_POST | 4 | 4 |

The showcase has **five answer-route types** and six types including catalog work. P05 accounts for **41/66 answer steps (62.1%)**, or **51/93 total dispatches (54.8%)**. Its answer accuracy is **46/50 (92%)**. This is deliberate workload curation, not a claim of representative traffic or improved balance on the unchanged full set.

See the [full question ledger](docs/results/accuracy-routing-v2.md#full-question-ledger) for actual route/question assignments.

## Cost estimator

The estimator retains the **Extra Trees log-latency prior** and adds an **Extra Trees calibration model over shared query context**. The correction uses source/row counts, requested hits, eligible vectors, operation type, source payload, join fan-out, and elapsed time since the last operator.

Each planning decision takes **one activity snapshot for all eligible routes**. The calibrator applies the same positive factor to their predicted times, preserving the prior's route ordering. Standalone retraining and route-specific corrections improved prediction error but introduced more route mistakes in development; those candidates were not deployed. No route quotas or desired distribution are learning targets.

The prediction covers **operator execution + evidence materialization + result assembly in milliseconds**. It excludes planning, LLM/network calls, query compilation, embeddings, and serialization. Calibration improves timing estimates; it does not promise faster end-to-end answers or increased fastest-route accuracy.

Calibration uses a fixed source/question-grouped train/tune/test split of the captured current operations, with separate physical coverage and pause probes. The test partition is held out from the **new calibrator**; the retained prior may have seen some sources/probes during earlier training. This is a development replay on the resident corpus, not a blind unseen-paper test.

Activation binds the model to the generation, feature/code contract, runtime environment, and FAISS thread count. Incompatible generations use analytical work estimates, which are not measured milliseconds. See the [estimator report](docs/results/estimator-choice-v2.md) for training counts, errors, route distributions, and validation qualifications.

Prediction factor is `max(predicted/observed, observed/predicted)`: **1× is perfect**. Fastest-route accuracy compares the selected route with timed eligible alternatives. “Within 20%” means execution took at most 1.2 times the fastest alternative.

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

The [evaluation report](docs/results/accuracy-routing-v2.md) and [JSON](docs/results/accuracy-routing-v2.json) contain every question, grade, route, and failure for the 295-question run.

### Answer quality by category

The collection includes 283 core questions and 12 discovery/linked-evidence questions. The 50-question showcase is a subset, not an additional test set. Every question in this run, including failures, is included in the scores.

| Category | Questions | Engine complete | Partial | Wrong | Unanswered | Engine strict success | Fresh text RAG strict success |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Figure captions / context | 76 | 74 | 1 | 0 | 1 | 74/76 (97.4%) | 76/76 (100.0%) |
| Methods / explanations | 90 | 70 | 4 | 4 | 12 | 70/90 (77.8%) | 81/90 (90.0%) |
| Cross-paper | 5 | 0 | 3 | 2 | 0 | 0/5 (0.0%) | 0/5 (0.0%) |
| Numerical | 60 | 57 | 1 | 2 | 0 | 57/60 (95.0%) | 3/60 (5.0%) |
| Mixed pilot | 26 | 20 | 1 | 0 | 5 | 20/26 (76.9%) | 7/26 (26.9%) |
| Discovery / linked extension | 12 | 10 | 0 | 1 | 1 | 10/12 (83.3%) | 8/12 (66.7%) |
| Charts / visual evidence | 26 | 24 | 1 | 1 | 0 | 24/26 (92.3%) | 3/26 (11.5%) |

| Collection | Engine strict success | Text RAG strict success |
| --- | --- | --- |
| Core 283 | 245/283 (86.6%) | 170/283 (60.1%) |
| Discovery / linked 12 | 10/12 (83.3%) | 8/12 (66.7%) |
| Curated 50 | 46/50 (92.0%) | 20/50 (40.0%) |
| All 295 | 255/295 (86.4%) | 178/295 (60.3%) |

Core engine outcomes: **245 complete, 11 partial, 9 wrong, 18 unanswered**. Expanded engine outcomes: **255 complete, 11 partial, 10 wrong, 19 unanswered**. Expanded text-RAG outcomes: **177 complete, one correct expected refusal, 14 partial, 9 wrong, 94 unanswered**. Partial answers are not strict successes; unanswered includes rejected output and compiler/runtime blocks.

**Numerical accuracy is 57/60 (95%)**, with one partial and two wrong answers. Typed schemas distinguish row subsets from complete source populations and single-source arithmetic from cross-source reductions. Source hints distinguish benchmarks/common words from reporting papers; count/population guidance is consistent across translators.

Figure-context scores concern captions/explanations, not general visual comprehension. Charts score **24/26 (92.3%)** with automatic image-aware grading on both variants. The chart set was deliberately curated using development outcomes and is not an unseen-paper benchmark.

### Fresh text-only RAG baseline

The baseline uses the same corpus and DeepSeek/inference.net, global lexical/vector passage fusion, 20 spans / 28,000 characters and one answer call. It receives no structured cells, visual descriptions, images or database arithmetic. It can calculate from explicitly retrieved text numbers.

All 295 baseline questions use citation IDs constrained to the offered source-map keys; this run had **zero citation-format errors**. Both variants use the same question-scoped rubric. The judge can see reference chart images for both, while baseline answering cannot.

Text RAG remains stronger on methods (**81/90 vs 70/90**) and captions (**76/76 vs 74/76**); the structured engine leads on numerical queries (**57/60 vs 3/60**), charts (**24/26 vs 3/26**) and pilot controls (**20/26 vs 7/26**). Neither system fully answered the five cross-paper questions.

The engine and baseline use the same provider and scoring references. The baseline ran in a separate batch, so latency is not a controlled paired speed comparison.

### Actual answer routes by category

| Category | N_POST | N_ORDER | P05 | P06 | P05_POST | P06_POST |
| --- | --- | --- | --- | --- | --- | --- |
| Figure captions / context | 0 | 0 | 150 | 1 | 0 | 0 |
| Methods / explanations | 0 | 0 | 156 | 1 | 2 | 1 |
| Cross-paper | 5 | 2 | 3 | 0 | 0 | 0 |
| Numerical | 32 | 28 | 0 | 0 | 0 | 0 |
| Mixed pilot | 9 | 2 | 17 | 0 | 1 | 1 |
| Discovery / linked extension | 0 | 0 | 12 | 0 | 2 | 4 |
| Charts / visual evidence | 0 | 0 | 31 | 0 | 0 | 0 |

### Estimator measurements

The [local estimator replay](docs/results/estimator-choice-v2.md) times alternatives for the captured QA operations. It includes auxiliary catalog/compiler retrieval. Of 671 captured dispatches, **670 across 294 questions** executed successfully; one numerical request was refused because no stored values satisfied its conditions. Questions can have timed lookups before a later answer failure.

| Collection | Operations | Fastest route | Within 20% of fastest | Median prediction factor | Within 2× of actual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full QA replay, warm | 670 | 635/670 (94.8%) | 652/670 (97.3%) | **1.11×** | 650/670 (97.0%) |
| Calibration-held-out QA, warm | 163 | 158/163 (96.9%) | 160/163 (98.2%) | **1.12×** | 156/163 (95.7%) |
| Calibration-held-out QA + coverage, warm and paused | 202 | 189/202 (93.6%) | 194/202 (96.0%) | **1.14×** | 192/202 (95.0%) |
| Calibration-held-out after pause | 21 | 14/21 (66.7%) | 16/21 (76.2%) | **1.37×** | 20/21 (95.2%) |

**Route-choice scores are preserved, not improved by calibration.** Within the same local replay, median prediction mismatch falls from 1.27× to 1.11× overall and from 1.28× to 1.14× on the calibration-held-out mixture. Full-replay totals include training/tuning operations; paused routing remains weaker. These measurements do not establish concurrent end-to-end performance.

| Question category | Timed operations | Fastest route | Within 20% | Median prediction factor |
| --- | ---: | ---: | ---: | ---: |
| Figure captions / context | 188 | 185/188 (98.4%) | 187/188 (99.5%) | 1.10× |
| Methods / explanations | 250 | 245/250 (98.0%) | 248/250 (99.2%) | 1.11× |
| Cross-paper | 24 | 22/24 (91.7%) | 23/24 (95.8%) | 1.20× |
| Numerical | 72 | 57/72 (79.2%) | 62/72 (86.1%) | 1.20× |
| Mixed pilot | 52 | 46/52 (88.5%) | 50/52 (96.2%) | 1.14× |
| Discovery / linked extension | 30 | 29/30 (96.7%) | 30/30 (100.0%) | 1.13× |
| Charts / visual evidence | 54 | 51/54 (94.4%) | 52/54 (96.3%) | 1.10× |

Across **765 successful operation/state cases**, eligible alternatives returned matching evidence and results. Two refused cases are the same invalid numerical request in warm and paused states. The report also records a separate fresh forward timing check. Physical replay routes can differ from the saved natural-language run because execution state differs; the observed answer-route tables above remain tied to that answer run.

The fresh forward check balances ten physical queries per family (numerical, semantic, hybrid), with new timings in each state:

| State | Operations | Fastest route | Within 20% | Median prediction factor |
| --- | ---: | ---: | ---: | ---: |
| Warm | 30 | 25/30 (83.3%) | 28/30 (93.3%) | 1.32× |
| After a pause | 30 | 16/30 (53.3%) | 19/30 (63.3%) | 1.37× |

This exposes the remaining routing weakness after pauses; calibration preserves those choices rather than repairing them. Rare expensive misses also matter: the 202-case calibration-held-out mixture totals **2.69s** of selected execution versus **1.37s** for the measured fastest alternatives. Good median error and high pass counts do not imply optimal total execution time.

### Latency and model cost

| Category | Engine median seconds | RAG median seconds | Engine answer cost USD | RAG answer cost USD |
| --- | --- | --- | --- | --- |
| Figure captions / context | 4.39 | 1.84 | 0.1343 | 0.0600 |
| Methods / explanations | 4.67 | 1.90 | 0.1601 | 0.0713 |
| Cross-paper | 10.14 | 1.77 | 0.0275 | 0.0041 |
| Numerical | 3.32 | 1.44 | 0.1286 | 0.0441 |
| Mixed pilot | 4.09 | 1.52 | 0.0847 | 0.0179 |
| Discovery / linked extension | 7.82 | 2.55 | 0.0501 | 0.0087 |
| Charts / visual evidence | 6.69 | 1.46 | 0.0414 | 0.0180 |

Across 295: engine median **4.48s**, text RAG **1.65s**; known answer-model costs **USD 0.6268** and **USD 0.2240**, respectively. These cover the reported answering runs only and exclude judging, ingestion, embeddings, preflight, other runs, and coding-agent work. Most end-to-end time is inference rather than database execution.

### Evaluation qualifications and remaining limitations

- Overall accuracy is **86.4% (255/295)**, below the desired 90%; a curated showcase scoring 92% does not change that denominator.
- Cross-paper execution remains weak: zero of five complete, three partial and two wrong.
- Source/table/metric interpretation and incomplete ingestion can still produce errors; the numerical values of existing records were not manually patched.
- Method explanations and some caption queries still lose to text-only retrieval. Runtime semantic checking can reject a useful draft or accept a mistaken interpretation.
- Automatic judgments and reference-population ambiguities remain; these are development assessments, not independent human gold. The final chart set is curated.
- The full question mix is still P05-heavy. The showcase intentionally changes intent coverage and is labeled separately.
- Warm replay timing predictions improve, but route ordering is unchanged. Paused hybrid/numerical routing remains weaker, and concurrent performance of the updated estimator is unmeasured.

## Reproduction and verification

### Read saved results first

[Answer evaluation](docs/results/accuracy-routing-v2.md), [estimator replay](docs/results/estimator-choice-v2.md), [JSON aggregation](docs/results/accuracy-routing-v2.json), [question ledger](docs/results/accuracy-routing-v2.md#full-question-ledger), and [final chart set](data/revamp/corpus-v1/qa/chart-demo-v1.json) are the evaluation entry points for this README.

The populated runtime requires the published descriptor/generation, original source bindings, embedding arrays, native indexes/model artifacts, and relevant `data/revamp/` / `artifacts/revamp/` files. A fresh code checkout must restore those or reconstruct the relevant stages. Use the active descriptor above for the 100-paper corpus; the [corpus rollout guide](docs/corpus-rollout.md) documents publication prerequisites.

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

To aggregate the completed local improvement run without inference:

```sh
uv run python scripts/evaluate_improvements_v2.py report
uv run python scripts/report_improvements_v2.py
```

Fresh inference entry points are `evaluate_improvements_v2.py run` and `rerun_text_baseline_v3.py`; the offline audit is `audit_improvements_v2.py`. A repeat with changed code/model/schema requires new versioned output paths and frozen manifests. Existing complete runs retain their original code/script bindings; do not overwrite or bypass them.

The estimator replay uses `improve_estimator_v2.py` for measurement, calibration, and compatible activation; `audit_estimator_choice_v2.py` for the frozen forward check; and `report_estimator_choice_v2.py` for report rendering. It uses captured operations/vectors and a preserved prior model, with no inference. Measurements and binding-sensitive snapshots live under `artifacts/revamp/estimator-choice-v2/`; preserve completed runs rather than overwriting them.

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

For details, see the [evaluation report](docs/results/accuracy-routing-v2.md), [documentation index](docs/README.md), and [script index](scripts/README.md).
