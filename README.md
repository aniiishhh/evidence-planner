# Evidence Planner

A **CSE 510 database implementation project** that answers questions about research-paper tables, charts, diagrams, and text. It uses **RocksDB for stored evidence and exact calculations**, **FAISS for search by meaning**, and a **cost-based planner to choose how to query them**.

For example, a user can ask:

- “Which configurations have the highest success rates?”
- “How does ShowUI select useful visual tokens from screenshots?”
- “In SkillWeaver, do synthesized skills beat the baseline on every shown website?”

The project follows the [original proposal](Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf). The main idea is to parse papers once, keep evidence with its source, and reuse it for many questions. An LLM translates the question and writes explanations; database code performs numerical filtering and arithmetic.

**Current state:** 100 papers are ingested. The query engine, planner, and teaching dashboard work. Overall answer accuracy is **86.4%**, with stronger numerical/chart results and weaker cross-paper results. The latest estimator update improves predicted times; it **does not improve route rankings or demonstrate a query speedup**.

## Start here

- [Main results](#main-results)
- [The 100 papers](#the-100-papers)
- [From a PDF to stored evidence](#from-a-pdf-to-stored-evidence)
- [RocksDB and FAISS](#rocksdb-and-faiss)
- [Catalog and catalog retrieval](#catalog-and-catalog-retrieval)
- [How a question is answered](#how-a-question-is-answered)
- [The planner’s routes](#the-planners-routes)
- [The estimator](#the-estimator)
- [The mock dataset](#the-mock-dataset)
- [Run locally](#run-locally)

## Main results

These are the saved results for **295 natural-language questions about the real papers**, recorded October 19, 2026. Partial answers count as failures in this table.

| Question category | Questions | Evidence Planner correct | Text-only RAG correct |
| --- | ---: | ---: | ---: |
| Numerical calculations | 60 | **57/60 — 95.0%** | 3/60 — 5.0% |
| Charts and visual comparisons | 26 | **24/26 — 92.3%** | 3/26 — 11.5% |
| Methods and explanations | 90 | 70/90 — 77.8% | **81/90 — 90.0%** |
| Figure captions and context | 76 | 74/76 — 97.4% | **76/76 — 100%** |
| Cross-paper comparisons | 5 | 0/5 — 0% | 0/5 — 0% |
| Other mixed/discovery questions | 38 | **30/38 — 78.9%** | 15/38 — 39.5% |
| **Overall** | **295** | **255/295 — 86.4%** | **178/295 — 60.3%** |

The engine had **255 complete, 11 partial, 10 wrong, and 19 unanswered** results. “Unanswered” includes requests blocked because the source, interpretation, or calculation could not be supported.

### What is the text-only RAG comparison?

RAG means retrieving relevant passages and giving them to an LLM to answer. Our baseline uses the same corpus and DeepSeek provider, with up to 20 literal text spans / 28,000 characters. It gets **no chart images, structured table cells, or database calculation tools**.

For example, text RAG can explain a method from a paragraph. If a question needs numbers buried in a table, or the shape of a curve, those passages may not contain the answer. Evidence Planner can retrieve structured values or the actual image instead.

| Overall measurement | Evidence Planner | Text-only RAG |
| --- | ---: | ---: |
| Median query time | 4.48 seconds | 1.65 seconds |
| Answer-model cost across 295 questions | $0.6268 | $0.2240 |

**The engine is more accurate overall, but is not faster or cheaper than this baseline.** The two batches ran separately, so these times are descriptive, not a controlled speed test. Costs exclude ingestion, embeddings, grading, and other runs.

These are development results, mostly automatically graded. The chart set is deliberately curated, and caption questions mainly test explanations rather than reading pixels. A separate curated 50-question demonstration scores 92%; it is a subset, not the overall score. See the [full answer report](docs/results/accuracy-routing-v2.md) for individual questions, grading, and failures.

## The 100 papers

The corpus focuses on **browser/web agents**, where papers often discuss overlapping benchmarks and report comparable kinds of measurements.

The collection script searched arXiv for **WebArena, WebVoyager, VisualWebArena, and MiniWoB**. It combined relevance-ranked results from these searches, removed duplicate versions, and retained accessible PDFs. Each paper’s version and file hash are recorded in the [paper manifest](data/corpus/manifest.json).

Examples include WebArena, Agent-E, AgentOccam, WebVoyager, VisualWebArena, and SteP. Fifteen papers were used to build the revised ingestion pipeline; the remaining 85 were then processed with it.

This is a purposeful collection, not a random literature sample. Sharing a benchmark name also does not guarantee that two papers used the same evaluation settings.

## From a PDF to stored evidence

Ingestion happens **before users ask questions**. Expected QA answers are not used to extract or fill in paper data.

```mermaid
flowchart LR
    PDF["Paper PDF"] --> Parse["Find text,<br/>tables + figures"]
    Parse --> Read["Interpret +<br/>validate"]
    Read --> Store["Store evidence<br/>in RocksDB"]
    Store --> Search["Embed search text<br/>for FAISS"]
```

| Step | What happens in simple terms |
| --- | --- |
| Find the document structure | **Docling** identifies text, tables, pictures, and their positions. Source images are cropped from the PDF. |
| Understand tables | **Qwen** identifies rows, headers, and which original PDF words belong to each cell. Code reconstructs the printed numbers from those words. |
| Understand visuals | **Gemma** describes chart axes, legends, panels, and diagram components. Qwen also proposes some approximate chart points, which undergo geometry checks. |
| Check the interpretation | Code checks source links, table structure, units, and which configuration owns each result. Unclear evidence is flagged rather than silently guessed. |
| Select text chunks | Body paragraphs and captions follow document reading order and section headings. Long paragraphs are split with overlap. These are original passages, not LLM-written summaries. |
| Publish the data | Save linked records in RocksDB, create searchable descriptions, embed them, and build FAISS. Integrity checks run before the generation becomes active. |

For illustration, a printed table cell such as **“72.5” under “Success (%)”** needs more than the number: its row, method, benchmark, conditions, unit, and source location must stay attached. The extraction can still assign a printed value to the wrong header or row; source-word selection reduces transcription errors but does not eliminate interpretation errors.

Text chunks retain their paper, section, and page references. Explicit mentions such as “Figure 3 shows…” and captions link text to visual regions. Nearby text is not automatically treated as proof of what a chart means.

At question time, **DeepSeek** handles interpretation, synthesis, image reading, and review. It can revisit up to two relevant source images. The ingestion models and the query-time model therefore have different jobs. Embeddings use **Qwen3 Embedding 4B**.

## RocksDB and FAISS

Think of **RocksDB as the evidence store** and **FAISS as the search-by-meaning index**.

| Storage | What we keep there | Example use |
| --- | --- | --- |
| **RocksDB** | Papers, passages, table rows/cells, exact values, units, configurations, chart/diagram descriptions, source links, and lookup/ordered indexes | Fetch success values, filter configurations, and calculate a maximum or mean. |
| **FAISS** | Vectors for passage text, table-row descriptions, chart-series context, and figure descriptions | Find passages or visuals about “reusable browser tools,” even when their wording differs. |
| **Local files** | Original PDFs, extracted layouts, image crops, and saved processing artifacts | Show the source chart or audit an extracted cell. |

A vector is a numerical representation of a piece of text’s meaning. Each vector points back to its full records in RocksDB. We do **not** create one vector for every scalar, and image pixels are kept as files rather than ordinary text vectors.

The real corpus contains **251,514 linked records**, **15,094 passages**, and **22,621 vectors**. Records follow relationships such as:

```text
Paper → table/figure region → row/configuration → cell → measurement
                    ↕
             passages and source locations
```

There are 28,001 measurement candidates, but only 7,852 eligible entries in the exact numerical index. Unresolved units, incomplete extraction, and other exclusions prevent every candidate from being used in calculations. Approximate chart coordinates are not treated as exact table numbers.

## Catalog and catalog retrieval

The **catalog is a directory of what can be queried**: papers, table/figure regions, captions, columns, row labels, units, and supported configuration fields. It is derived from the stored evidence when the query service opens the database. It is not a list of prepared questions and answers.

A **region** is one detected table or picture area in a paper. A chart region can contain multiple panels; a table can continue across several regions.

Here is a readable sketch of a catalog entry from our **fictional mock data**; this is not the literal serialized schema:

```text
Region:   mock-5101-0000-table-0
Paper:    Fictional study 0
Caption:  Fictional shopping configurations under one evaluation protocol
Columns:  Method, Backbone, Planning, Memory, Success (%), Latency (ms), ...
Labels:   Agent-000, Agent-001, ...; hierarchical, reactive, search, ...
```

The detailed catalog supplies column/row identifiers and units. **Numerical answer values are excluded from the compiler’s catalog**; execution fetches them from the evidence store.

**Catalog retrieval** means finding the useful directory entries before asking the LLM to interpret the query:

1. A local **BM25 keyword index** scores paper names, captions, headers, and row/configuration labels.
2. When word matches are weak, FAISS search can suggest relevant papers and regions by meaning. This search also goes through the planner.
3. Start with up to **12 regions**. If more context is needed, expand once within a **24,000-byte metadata budget**, keeping table continuations together.
4. Give the LLM this shortlist and relevant source context, then resolve the intended source and operation.

For example, “maximum success with hierarchical planning” matches **Success (%)** and **hierarchical**. The model can then identify the correct column and filter without receiving all 100 papers in its prompt. A shortlist is not proof that it contains every result needed for a whole-corpus calculation; completeness checks can block such a request.

## How a question is answered

```mermaid
flowchart LR
    Ask["Natural-language<br/>question"] --> Find["Find sources<br/>+ context"]
    Find --> Compile["Compile<br/>operations"]
    Compile --> Plan["Estimate +<br/>choose routes"]
    Plan --> Run["Execute<br/>in databases"]
    Run --> Answer["Check answer<br/>+ show evidence"]
```

**Example:** “In fictional study 0, what is the maximum success rate among configurations with hierarchical planning?”

- Catalog retrieval identifies the study, success column, and planning attribute.
- DeepSeek translates the request into an internal operation: **filter Planning = hierarchical, then MAX(Success)**. There is no custom query language for users to learn.
- The planner compares eligible implementations of that operation and chooses by estimated cost.
- Database code applies the filter and computes the maximum. The model does not invent the arithmetic result.
- Return the result, supporting rows, source references, and a trace of the candidate routes, estimates, and observed execution.

A method question instead retrieves source passages for explanation. A chart question can retrieve the relevant image and context for DeepSeek to read. A mixed request can search by meaning and then fetch numerical measurements linked to the results.

One question can trigger multiple database operations. Cross-paper requests are bounded to six logical operations. Combining values requires compatible metrics, units, benchmarks, and evaluation conditions; otherwise the engine should qualify or reject the comparison. The current cross-paper results show that this part remains weak.

## The planner’s routes

A **logical operation** describes the requested result, such as MAX after a filter. A **physical route** describes how to obtain it. The estimator compares routes that should produce the same result; it does not compare a numerical calculation with an unrelated text search.

A **posting list** is a shortcut from a column or region to its record IDs. A **covering index** holds the numeric values needed for execution as well as their order.

| Route | What it does | Where it can help |
| --- | --- | --- |
| **N_SCAN** | Read the measurement/cell records, then select the requested source and rows. | Reference implementation; avoids relying on specialized numeric indexes. |
| **N_POST** | Jump to the requested columns using posting lists, then filter and calculate. | Source-scoped calculations, filtered counts, means, and lookups. |
| **N_ORDER** | Use the exact Decimal covering/ordered index. | MAX/MIN/top-k and other supported numeric operations; ordering can avoid unnecessary work. |
| **P05** | Filter by paper/region/type first, then search that FAISS subset. | Narrow searches, such as explaining a method within one paper. |
| **P06** | Search the global FAISS index, then filter matches; expand the search if needed. | Broad searches across many papers. |
| **P05_POST / P06_POST** | Perform the corresponding semantic search, then use region postings to fetch linked measurements. | “Find passages about tools and show their measured results.” |
| **P05_SCAN / P06_SCAN** | Perform semantic search, then scan measurements to find the linked ones. | Equivalent reference alternatives for the same mixed requests. |

These are **nine candidates in three families**: numerical, semantic, and semantic-plus-measurement joins. Eligibility depends on the request and available data. We use exact FAISS search here, not approximate nearest-neighbor routes.

In the saved 295-question answer run, the 460 returned answer operations used **P05: 369, N_POST: 46, N_ORDER: 32, P06_POST: 6, P05_POST: 5, and P06: 2**. Catalog/compiler searches add other operations. P05 dominates because many questions are scoped explanations and captions; there is no forced rotation or quota. Scan routes remain reference alternatives and did not win in that run.

## The estimator

The estimator predicts **local database execution plus evidence/result assembly time**. It does not predict the LLM’s response time or the whole question’s latency.

It uses work-related inputs: selected rows/sources, vectors searched, dimensions, filters, requested hits, expected linked records/bytes, operation type, and recent activity. For example, searching one paper’s 100 vectors is different work from searching all 22,621 vectors.

### How we train it

We replay saved database operations, time their eligible routes in randomized order, and check that outputs agree. No LLM calls or expected QA answers are needed for this training.

The base predictor uses **Extra Trees**, a collection of decision trees that learns from those work features and measured times. The latest update adds another small tree model that calibrates the predicted time scale using shared query context.

For that update, 704 operations/probes plus pause checks produced **402 training, 163 validation, and 202 test operation/state cases**. Two refused validation cases were excluded from scoring. Source/question groups stay together. The new calibrator uses training data; validation selects its correction strength. The older retained predictor may already have seen some papers, so this is not a blind unseen-paper test.

**Important:** the deployed calibration scales all route predictions equally for a query. For example, correcting **10 ms / 20 ms** to **2 ms / 4 ms** preserves the winner. Alternative models that changed route rankings performed worse in development and were not deployed.

| Main estimator result | Outcome |
| --- | --- |
| Full warm QA replay | **635/670 (94.8%)** fastest; **652/670 (97.3%)** within 20% of fastest |
| Calibration-test timing predictions | Typical mismatch **1.28× → 1.14×**; predictions within 2× **85.6% → 95.0%** |
| Fresh balanced check, warm | **25/30** fastest |
| Fresh balanced check, after a pause | **16/30** fastest |

**Time predictions improved; route rankings did not.** Routing after pauses remains a weakness, and rare expensive misses still affect total time. These local replay results are separate from the answer evaluation above and do not establish an end-to-end speedup. See the [estimator report](docs/results/estimator-choice-v2.md).

## The mock dataset

The mock data gives us **known answers and controllable database sizes** without needing thousands of extra papers. It tests database operations and scaling; it is not scientific evidence or a substitute for real-paper QA.

A deterministic generator, using seed **5101**, creates 50 fictional studies for the 50K dataset. Each study has **199 configurations × five table metrics**, plus five approximate chart points: 1,000 measurement candidates per study.

Configurations vary by backbone, planning, memory, and task domain. Values have correlations, ties, missing entries, and deliberate unit conflicts. The generator creates the same linked papers, regions, rows, cells, measurements, passages, chart structures, and attributes as the real-data schema.

### What it looks like

These are actual generated rows from **Fictional study 0**:

| Method | Backbone | Planning | Memory | Success (%) | Latency (ms) | Cost (USD) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Agent-000 | Cedar-7B | hierarchical | none | 45.79 | 3216* | 0.032 |
| Agent-001 | Maple-14B | reactive | episodic | 43.47 | 2507 | 0.766 |
| Agent-002 | Oak-32B | search | retrieval | 60.83 | 3206 | 1.329 |

Steps, attempt counts, domain, protocol, source links, and other metadata are also stored. The asterisk marks an intentional unit-conflict flag; that latency is not accepted for exact arithmetic.

The 50K generation contains **231,300 linked records** and **10,200 genuine Qwen vectors**: 9,950 table-row representations, 150 passages, 50 chart-series representations, and 50 figure descriptions. All generated evidence is marked synthetic. PDFs and image pixels are not fabricated and passed off as real extraction.

RocksDB stores the mock records and numeric indexes. FAISS stores embeddings of the generated descriptions. Real and mock databases are opened separately. Smaller 1K, 10K, and 25K versions and an independent 1K seed are also available.

### How we query and test it

The natural-language MAX question used above translates to:

```text
Source:    Fictional study 0
Metric:    Success (%)
Condition: Planning = hierarchical
Operation: MAX
```

The seeded generator’s independent expected answer is **52.79%**. This checks all matching configurations, not just the three displayed rows.

Automated mock tests normally submit **typed database operations directly**, bypassing the LLM translation step. They load separately saved generator truth into SQLite, calculate an independent expected result, and compare IDs, values, counts, and exact arithmetic with our routes. Checks include MAX, means, grouping, missing values, and capability filters.

The saved attribute study passed **14 targeted oracle cases**, including two at 50K and six on an independent 1K seed. These are not 50,000 natural-language questions or a comprehensive semantic-search benchmark. See the [mock study](docs/results/units-and-mock-attributes-v2.json).

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). **The populated databases, PDFs, embeddings, and trained model artifacts are local data, not bundled with Git.** Restore the published data/artifacts before running the populated demo; a code checkout alone is insufficient.

```sh
uv sync --locked
uv run evidence serve
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/). The dashboard accepts natural-language questions and shows answers, source evidence, and planner traces. The CLI uses the same engine:

```sh
uv run evidence ask "How does ShowUI select useful visual tokens from screenshots?"
```

To open the separate 50K mock dataset:

```sh
uv run evidence serve --port 8766 --descriptor data/revamp/mock-attributes-5101/50000/searchable.json
```

Configure private credentials using [.env.example](.env.example). Voyager supplies embeddings/ingestion models; query-time DeepSeek uses OpenRouter with inference.net. Replaying cached calls is not a fresh inference speed measurement. Rebuilding extraction or retraining requires the corresponding optional dependencies and saved inputs.

## Code and further reading

| Location | Responsibility |
| --- | --- |
| `src/evidence_planner/revamp/` | Ingestion adapters, evidence schema, catalog, planner, operators, estimator, and answer pipeline |
| `src/evidence_planner/vectors.py` | FAISS access paths |
| `src/evidence_planner/revamp/web/` | Teaching dashboard |
| `scripts/` and `tests/` | Ingestion/evaluation commands and focused checks |
| `data/` and local `artifacts/` | Manifests, references, published data, and saved runs |

For details: [answer results](docs/results/accuracy-routing-v2.md), [estimator results](docs/results/estimator-choice-v2.md), [script guide](scripts/README.md), and [document index](docs/README.md).
