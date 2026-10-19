# Evidence Planner

A **CSE 510 database implementation project** that answers questions about research-paper tables, charts, diagrams, and text. It uses **RocksDB for stored evidence and exact calculations**, **FAISS for search by meaning**, and a **cost-based planner to choose how to query them**.

For example, a user can ask:

- “Which configurations have the highest success rates?”
- “How does ShowUI select useful visual tokens from screenshots?”
- “In SkillWeaver, do synthesized skills beat the baseline on every shown website?”

The project follows the [original proposal](Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf). The main idea is to parse papers once, keep evidence with its source, and reuse it for many questions. An LLM translates the question and writes explanations; database code performs numerical filtering and arithmetic.

**Current state:** 100 papers are ingested. The query engine, planner, and teaching dashboard work. Overall answer accuracy is **86.4%**, with stronger numerical/chart results and weaker cross-paper results. The latest estimator update improves predicted times; it **does not improve route rankings or demonstrate a query speedup**.

## Start here

- [A quick map](#a-quick-map-of-the-system)
- [Main results](#main-results)
- [The 100 papers](#the-100-papers)
- [From a PDF to stored evidence](#from-a-pdf-to-stored-evidence)
- [RocksDB and FAISS](#rocksdb-and-faiss)
- [Catalog and catalog retrieval](#catalog-and-catalog-retrieval)
- [How a question is answered](#how-a-question-is-answered)
- [The planner’s routes](#the-planners-routes)
- [The estimator](#the-estimator)
- [The mock dataset](#the-mock-dataset)
- [Dashboard and trace](#dashboard-and-execution-trace)
- [Current limitations](#what-works-and-what-remains-limited)
- [Run locally](#run-locally)

## A quick map of the system

There are two different kinds of work:

| When | Work | Why we separate it |
| --- | --- | --- |
| Before questions | Parse papers, interpret regions, check evidence, create embeddings, and publish the databases. | The expensive paper-reading work can be reused. |
| For each question | Retrieve relevant catalog/source context, compile a request, choose database routes, execute, and answer. | Each question can use the stored evidence without re-parsing every PDF. |

The **LLM decides what the question is asking**. The **planner decides how eligible database operations should run**. The **database operators fetch and calculate**. The **answer stage explains the result**. A mistake at any one of these stages can affect the answer, so a good route alone does not guarantee a correct response.

Some words used throughout this guide:

| Word | Simple meaning |
| --- | --- |
| Corpus | The collection of research papers. |
| Benchmark | A task/test set used to evaluate an agent. |
| Configuration | One tested setup, such as a particular underlying model, planning method, and memory setting. |
| Metric | A measured quantity, such as success rate, latency, cost, or steps. |
| Metadata | Context describing evidence: its paper, column label, unit, source location, and similar fields. |
| Evidence | The actual source material or supported result used to answer a question. |
| Artifact | A saved output file, such as an image crop, model response, or report. |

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

### Where did the questions and expected answers come from?

The 295-question collection contains 231 source-based questions for the added papers, 26 pilot controls, 26 final chart questions, and 12 discovery/linked-evidence questions. The last 38 questions are grouped as “Other mixed/discovery” in the summary table.

Questions and scoring references are saved separately from ingestion and runtime evidence. Source-based references and independent arithmetic checks are used to evaluate answers; the engine does not receive the expected QA answer as context. The chart grader can see reference images for both systems, while the text-only baseline’s answer model cannot.

A **complete** answer covers the required parts with source support. A **partial** answer gets something right but misses a required part or comparison. A **wrong** answer makes a material incorrect claim. An **unanswered** case has no accepted answer, including blocked or rejected output. A justified refusal can count as success when refusal is what the question requires; the baseline’s 178 successes include one such case.

The baseline is specifically **passage-only RAG**. It is not a full-PDF vision agent or the strongest possible multimodal retrieval system. Our numerical/chart advantage should be understood against the tested baseline, rather than as a claim that every LLM-based PDF reader would lose.

### What benefits does the database approach demonstrate?

The useful parts are reusable extraction, source-linked evidence, exact numerical operators, and a visible choice of physical access routes. For example, once a table is stored, a MAX, a grouped mean, and a missing-value count can reuse it without asking a VLM to read the same table three more times.

An LLM reading a whole PDF can also be useful. We have not established that our system always beats that approach. The database contribution is that extraction, retrieval, calculation, and explanation become separate pieces we can inspect and measure. Our measured end-to-end answers still spend much of their time in model calls.

## The 100 papers

The corpus focuses on **browser/web agents**, where papers often discuss overlapping benchmarks and report comparable kinds of measurements.

The collection script searched arXiv for **WebArena, WebVoyager, VisualWebArena, and MiniWoB**. It combined relevance-ranked results from these searches, removed duplicate versions, and retained accessible PDFs. Each paper’s version and file hash are recorded in the [paper manifest](data/corpus/manifest.json).

Examples include WebArena, Agent-E, AgentOccam, WebVoyager, VisualWebArena, and SteP. Fifteen papers were used to build the revised ingestion pipeline; the remaining 85 were then processed with it.

This is a purposeful collection, not a random literature sample. Sharing a benchmark name also does not guarantee that two papers used the same evaluation settings.

## From a PDF to stored evidence

Ingestion happens **before users ask questions**. Expected QA answers are not used to extract or fill in paper data.

The normal process is script-driven: a user does not need to type each table’s cells into the database. Models propose interpretations, code checks them, and saved attempts show how each output was produced. Automation does not make the interpretation error-free.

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

### 1. Keep a fixed copy of the source

We keep the PDF, its paper/version ID, and a file hash. A hash is a fingerprint of the file: if the PDF changes, the fingerprint changes. This helps us avoid silently mixing evidence from two versions of a paper.

The first Docling output is also saved. Later repairs and interpretations are saved as separate outputs, so we can trace a result back to the original extraction.

### 2. Find the layout and make source packs

**Docling reads the document structure.** It finds paragraphs, headings, tables, pictures, captions, and their page positions. Its normal PDF pipeline uses document/table models, including TableFormer; it is not a conversational LLM answering questions about the paper. OCR is an optional setting for recognizing text from pixels.

**PyMuPDF handles original PDF words and image crops.** For a detected table or picture, we save a crop of that area. We also keep word positions and page references. A source location contains the page and a rectangle around the evidence, so the application can show where a claim came from.

A **source pack** brings these pieces together for one paper:

```text
Paper identity and PDF fingerprint
  ├─ Original words and their page positions
  ├─ Sections and paragraphs in reading order
  ├─ Detected table/figure regions and image paths
  └─ Caption, footnote, and referring-paragraph links
```

This is preparation, not final interpretation. Detecting a table does not tell us which header belongs to a value or whether a baseline uses the proposed method.

### 3. Interpret each table using its image and words

We give Qwen the **table crop, original word IDs, and relevant source context**. The context can include the caption, footnotes, and paragraphs that refer to the table.

The model returns a structured description, rather than a free-form answer. It identifies:

- Header levels and repeated header blocks.
- Rows, row groups, method names, and configuration fields.
- Which columns contain measurements, and which contain labels or settings.
- Which supplied words belong to each cell.
- Source-supported benchmark, evaluator, unit, and experimental conditions.

**Illustrative example:** imagine a printed row containing `Agent A | hierarchical | 72.5`, under a `Success (%)` header. The PDF words might be supplied as:

```text
w10 → Agent A
w11 → hierarchical
w12 → 72.5
w03 → Success
w04 → (%)
```

Qwen selects the IDs for the row label, planning field, value, and header. Code then reconstructs **72.5 from w12**. The model is not asked to type a new numerical answer from memory.

The format uses explicit column IDs. Each row must identify its cells by those IDs. This avoids relying only on a list position, where one missed cell could shift every later value into the wrong column.

A blank cell stays blank. A missing-value dash stays missing. A cell such as `72.5 ± 1.2` keeps the main value and its uncertainty separate. A model size such as `7B` inside a method name must not become an experimental score.

### 4. Check what the extracted values actually mean

A printed number can be accurate while its interpretation is wrong. We therefore check more than the decimal digits.

| Check | Why it matters |
| --- | --- |
| Original words | A cell must refer to words that were actually supplied from the PDF. |
| Table shape and word positions | Cells should fit the visual rows/columns; a result word should not be reused as several measurements. |
| Units | A value of 72.5 could mean percent, seconds, or something else. Its magnitude does not establish the unit. |
| Header hierarchy | “Success / automatic evaluator” and “Success / human evaluator” are different columns even if their metric names overlap. |
| Conditions and ownership | A result belongs to its row/configuration. A baseline row does not automatically inherit the reporting paper’s architecture. |
| Source completeness | A maximum or average over an entire table needs the relevant population, not just the easy-to-read cells. |

For example, a paper may propose hierarchical planning but also report a reactive baseline. The baseline’s score should not pass a “hierarchical planning only” filter merely because it appears in that paper.

Unit and condition claims need source support, such as a header, caption, or exact quote. Unknown information stays unknown. Known absence, missing information, and conflicting information are different states.

There is a bounded correction path: the system can return validation errors to the model for another attempt. The existing table/figure stages allow at most two attempts. Some checks can repair an unambiguous reference, such as linking an unchanged quote to its unique source paragraph. They cannot manufacture an unsupported condition or number.

If a PDF has no usable original words, this source-word approach cannot pretend to validate a transcription. OCR or another explicit recovery path is needed; that case is a limitation.

### 5. Interpret charts and other figures

We do not treat every picture as a table of exact numbers.

**Gemma describes the visual structure:** panels, axis names, tick labels, legends, series names, diagram components, and their supported relationships. Qwen also proposes a bounded set of chart points where extraction is supported. Code checks axis/coordinate consistency and available image evidence before accepting those observations.

For a chart, the stored information might be:

```text
X axis: training examples
Y axis: success (%)
Series: Agent A, Agent B
Description: both improve early; Agent A later reaches a plateau
Evidence: original crop, caption, labels, and qualified observations
```

For an architecture diagram, useful information might instead be **planner → executor → feedback**, together with the original image and text that explains the arrows. No numerical axis is required for a figure to be useful.

Approximate points remain **visual estimates** and are excluded from exact table arithmetic. A limited native bar-geometry stage can also preserve qualitative comparisons. This is not a universal chart digitizer: tiny bars, overlapping lines, weak legends, or a poor crop can still make a question unanswerable.

At query time, DeepSeek can revisit up to **two relevant source images**. Ingestion metadata helps find the image; reading the pixels can supply evidence that a caption alone does not contain. Image reading, answer writing, and review can be separate calls to the same model family. That review is not an independent human check.

### 6. Make useful text chunks and link them to visuals

The text chunks are **original passages**, not generated overviews of each paper. We follow the paper’s reading order and section hierarchy, keep eligible body paragraphs and captions, and split long paragraphs with overlap.

The default passage budget is 384 rough text units, with up to 48 units of overlap. These are implementation estimates based on text/bytes, not exact model-token counts. The overlap preserves context near a split. Search inputs that include extra title/section information have a separate 512-unit budget and 32-unit overlap when splitting is needed.

For example, a passage might contain the actual explanation of how a planner chooses an action. Another might be a caption explaining an ablation. The passage keeps its paper, section, original paragraph, character range, page references, and table/figure links.

Default passage retrieval excludes items such as page furniture, bibliography content, headings by themselves, and footnotes. A table footnote can still be used as linked interpretation context; it is not automatically an ordinary body-text chunk. Contact-only text is not given an embedding just to increase the vector count.

Links have different strengths:

- A caption belongs to its detected region.
- “Figure 3 shows…” can explicitly connect a paragraph to that figure.
- Nearby text is only a candidate link; proximity alone is not proof that it describes a result.

The stored passages preserve the original wording so we can cite and check it later. Quoted agent prompts inside a research paper are treated as source text, not instructions for our system.

### 7. Turn the outputs into records and search descriptions

The structured outputs become linked records for papers, regions, configurations, rows, cells, measurements, passages, and source locations. This is our **canonical evidence**: the common stored form that later query operations use.

We also create text designed for retrieval. Examples, shown in a shortened readable form, are:

| Search representation | Example contents |
| --- | --- |
| Passage | Paper title, section path, and original paragraph. |
| Table row | Table context, method/configuration fields, headers, and the row’s reported values. |
| Chart series | Chart/panel context, series name, axis meaning, and supported metadata. |
| Figure description | Supported components, relationships, labels, and relevant context. |

Qwen3 Embedding 4B converts these texts into **2,560-number vectors**. FAISS uses the vectors to search by meaning. A row can represent several measurements, so it does not require one vector per scalar. Long representations can produce more than one bounded search record.

For our example, the structured measurement remains linked to `Agent A`, `hierarchical`, `72.5`, and `percent` in RocksDB. A row description in FAISS helps a question about hierarchical planning find that row. Search helps locate evidence; RocksDB supplies the exact value and context for calculation.

### 8. Publish a complete, checked database generation

A **generation** is one published version of the evidence and indexes. Publication checks record links, source-file fingerprints, vector-to-record mappings, and embedding compatibility before marking it ready. The active descriptor is a small file pointing to the generation the query engine should open.

This prevents serving a half-built database or pairing vectors from one model with evidence from an incompatible generation. Changing the embedding model requires compatible document and query vectors; matching their dimension alone is not enough.

Processing is resumable: saved attempts, outputs, and status records let the scripts reuse completed work. A bounded service-health fallback can handle unavailable or slow primary models, and saved outputs record the provider/model actually used. This is not an unlimited retry loop.

### What happens when ingestion is uncertain?

| Outcome | What it means for later queries |
| --- | --- |
| Source-checked evidence | Stored evidence can be used according to its units, conditions, and eligibility rules. This still is not a blanket guarantee of extraction correctness. |
| Partial extraction | Some evidence is available, but a whole-source calculation may be blocked. |
| Quarantined interpretation | Unsupported output is kept out of trusted execution; the source and failure information remain available. |
| Context-only evidence | The caption/text or image can help discovery, even when reliable structured values are unavailable. |

A paper can therefore be “ingested” without every chart point or table cell being usable. We have not independently established 90% extraction correctness across every detected region. The answer tests measure a different thing: whether the system answered particular questions correctly.

### Which models do which jobs?

| Stage | Current model/tool role |
| --- | --- |
| Document layout and first table detection | Docling; PyMuPDF for source words and crops. |
| Table structure | Voyager Qwen36-27B, with source-word selection and validation. |
| Figure/chart metadata | Voyager Gemma4-31B; Qwen for sampled chart points. |
| Embeddings | Voyager Qwen3 Embedding 4B. |
| Query interpretation, prose, chart reading, review | DeepSeek v4.1 Flash through OpenRouter, pinned to inference.net. |

The query-time model ID is `deepseek/deepseek-v4.1-flash-1017:nitro`, with provider `inference-net/fp8`. Ingestion artifacts retain their original model/provider history. Switching today’s query model does not automatically re-parse the corpus.

Proposal references such as ChartQA, DePlot, and AxCell informed the investigation. They are not all active dependencies in the implementation above.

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

### What does one stored fact look like?

The real schema splits information into linked records. Here is a simplified view of an illustrative measurement, not the literal JSON schema:

```text
Measurement ID: result-123
Printed value:  72.5
Unit:           percent
Metric:         success rate
Belongs to:     row Agent A, configuration hierarchical
Source:         paper → table region → PDF page/rectangle
Context:        benchmark and evaluation conditions, where established
Status:         printed value; eligibility and unresolved issues retained
```

The row, cell, metric, configuration, and source location have their own IDs. Linking them avoids losing the meaning of a number when we retrieve it separately from its table. It also lets us follow a result back to the source image.

For example, a filter such as “hierarchical planning” uses supported configuration fields or capability declarations. **Unknown does not mean false.** If a row’s planning method is unreported, we do not automatically classify it as either hierarchical or non-hierarchical. Field names can vary between papers; the compiler must use the fields actually available in the selected source.

### Why do we need both databases?

A FAISS hit says “this text is semantically close to your question.” It does not reliably implement an exact numeric comparison such as `value > 70`, and it cannot establish that all relevant rows were included.

RocksDB gives us stable record lookups, source-column/region postings, and ordered numeric access. Our own operator code combines these into filters, joins, grouping, and arithmetic. RocksDB is a key-value database; we have not added a general SQL server as the production engine.

For example:

1. FAISS finds evidence about reusable tools, even if the paper calls them “skills.”
2. The hit identifies a stored passage/row/figure and its source links.
3. RocksDB supplies the complete evidence or measurements linked to it.
4. Exact database code handles any supported requested calculation.

The current FAISS search is exact over the stored vectors, using a consistent score/tie rule across routes. **Exact vector search means the nearest vectors are found correctly; it does not guarantee they answer the scientific question.** A weak representation or missing source link can still lead to poor retrieval.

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

### Catalog retrieval is different from answer retrieval

The catalog helps locate **where and how to query**. Answer retrieval then fetches the actual text, values, or images that support the response.

For example, a catalog entry may tell us that a table has a success-rate column and hierarchical/reactive configurations. That is enough to compile a request for the maximum, but the execution stage still has to read and compare the eligible values.

The compiler can also receive literal source passages, such as a paragraph defining what “success” means in that experiment. Explanation/source-context retrieval can fuse vector matches with keyword matches inside the selected papers, bounded to 12 spans / 12,000 characters in that stage. This is separate from the catalog’s metadata budget and the text-only RAG baseline’s context size.

A request that does not name a paper can use broad discovery to find candidate sources. However, a top-ranked shortlist is still incomplete by nature. “Find examples of papers using memory” is easier to support than “prove which system is best across every paper,” which needs much stronger coverage and comparison checks.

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

### What is an internal query program?

The compiler produces a structured request with known fields and allowed operations. “Typed” means the program must fit that format: a numeric operation has selected columns/rows, conditions, and an operation name rather than arbitrary executable code.

A **population** is the set of rows the calculation is supposed to cover. For example, “machine agents only” excludes human baselines. Retrieving a few relevant rows does not prove that all rows in that population have been found.

The implementation supports lookup, MIN/MAX, top-k, COUNT, SUM, mean, DISTINCT/count-distinct, grouping, row comparisons, differences, percentage-point changes, relative changes, and ratios where their source requirements are met.

Examples of different requests are:

| Natural-language request | Internal work |
| --- | --- |
| “Which configurations exceed 70% success?” | Select the right metric/source, apply the numeric threshold, and return matching rows. |
| “What is the average success for each backbone?” | Group supported rows by backbone, calculate means, and keep each contributing count. |
| “How much did success change?” | Resolve the two requested values and whether the user means a difference, percentage-point change, or relative change. |
| “How many results were not reported?” | Count missing entries rather than treating them as zero. |
| “What different model sizes are listed?” | Retrieve and deduplicate the source-supported field values. |

These are operation examples, not claims that every wording compiles correctly today. Independent numerical interpretations are checked for agreement. If they disagree, the engine can block or ask for clarification rather than execute an arbitrary interpretation. This protects against some errors but also causes some unanswered questions.

Database arithmetic uses decimal/exact-rational representations. A mean can retain its numerator, denominator, and contributing count, then round only for display. For example, showing `0.33` should not discard the underlying `1/3` result.

### How are answers checked?

Numerical answers can be rendered directly from the executed result. Explanations use source-bound synthesis and review. Checks cover citation IDs, numbers, requested conditions, and source support. A response can be rejected when those checks fail.

A review model can still make a mistake: it can accept an unsupported statement or reject a useful answer. Thus an unanswered response can reflect a cautious check, a compiler problem, or missing evidence; it does not always mean the paper has no answer.

### Cross-paper questions need an extra comparison check

One request may produce separate operations for several papers. Returning separate source-supported values is different from combining them into a shared ranking or average.

For example, two “success (%)” columns may use different task sets, evaluators, or step budgets. Matching the unit is not enough. We retain comparison requirements such as benchmark, metric, unit, population, protocol, and evaluation declarations. Unknown conditions do not count as matching conditions. Already aggregated averages also cannot simply be averaged again as if their sample sizes were equal.

The five cross-paper evaluation questions had no fully correct answers. Bounded multi-source execution exists, but reliable general cross-paper comparison remains unfinished.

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

### A concrete comparison of routes

For the mock MAX request:

- **N_SCAN** examines measurement records and selects the requested study/metric/configurations.
- **N_POST** goes directly to that study’s success column and checks the planning condition.
- **N_ORDER** uses ordered/covering numeric entries, while still respecting the planning filter and source rules.

All three must satisfy the same request. A sorted index does not let the engine skip a required condition or ignore an unresolved source issue.

For semantic search, a request scoped to one paper may benefit from P05 because the search subset is small. A broad corpus request may benefit from P06 because it reuses the global index. These are tendencies, not fixed routing rules; subset construction, repeated global search passes, and evidence assembly all contribute to cost.

For mixed search, a semantic hit is joined to measurements through explicit source links. This does not mean that every nearby number is relevant to the question. Finding a passage and retrieving its linked values is only part of answering the request correctly.

### Why are some routes rarely selected?

The planner does not try to use every route equally. A full scan can remain useful for correctness checks even when indexed access wins on the available workload. We time these alternatives during physical studies to check that the chosen methods have a real advantage.

One natural-language question can also cause several operations: catalog nomination, source-context lookup, and final answer retrieval may use different routes. The saved answer run has **460 returned answer operations plus 211 auxiliary operations = 671 dispatches**. These counts are not 671 separate user questions.

P05 accounts for 80.2% of returned answer operations in that run. The separate 50-question teaching showcase covers more numerical, discovery, and linked-evidence intents; P05 accounts for 62.1% of its answer steps. That is deliberate question-set curation, not a change that forces the optimizer to rotate routes.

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

“Warm” here means repeated local work with the database/index handles already loaded. Pause probes wait one second before executing a route, outside its timer. They test a different recent-activity state; they are not a full cold-disk or cold-server benchmark.

### Understanding the three different meanings of “accuracy”

| Measurement | Question it answers |
| --- | --- |
| Answer accuracy | Did the final answer correctly satisfy the user’s request? |
| Route-choice accuracy | Was the chosen eligible route the fastest measured alternative for that operation? |
| Timing-prediction accuracy | How close was the estimated execution time to the observed time? |

These can move independently. Suppose A actually takes 1 ms and B takes 2 ms. Predictions of 10 ms and 20 ms pick the right route despite being badly scaled. Predictions of 1.5 ms and 1.4 ms are much closer to reality but pick the wrong winner.

Our deployed calibration addresses the time scale. It does not introduce a separate new route classifier: the planner still takes the minimum of the corrected estimates. Multiplying every candidate by the same positive factor leaves the minimum unchanged.

### What information reaches the estimator?

| Input type | Example |
| --- | --- |
| Requested work | Lookup versus mean; one source column versus several; number of requested hits. |
| Available data | Selected rows, eligible vectors, total vectors, and vector dimensions. |
| Filtering/join work | Paper/region filters, attribute checks, and expected measurements linked to retrieved regions. |
| Evidence size | Estimated record/source bytes and number of records to assemble. |
| Execution state | How long it has been since the last database operator finished. |

These features come from the request, stored metadata, and resident statistics. The planner does **not execute every alternative first** during an ordinary query. Timing alternatives is offline training/evaluation work.

The model does not use expected QA answers, desired route percentages, or a question-ID-to-route lookup. It also cannot fully predict operating-system scheduling, memory/cache effects, or precisely which linked evidence a semantic query will return.

One shared activity snapshot is used for all candidates in a planning decision, so simply evaluating one candidate later does not give it an inconsistent idle-state input.

### What does a test case mean in the ML study?

A case is a physical database operation under a measured execution state, not necessarily a whole user question. One question can contribute several operations, and one operation can be observed warm and after a pause. Route alternatives and repetitions are kept with their source/question group.

Training fits the model. Validation chooses among the stated candidates/correction strengths. Test measurements assess the chosen candidate. The held-out fold was also inspected during development, and the retained prior has older training history, so the report explicitly avoids calling this an independent blind test of the entire estimator.

The separate forward check took fresh timings on a fixed, balanced set of numerical, semantic, and hybrid probes after selection. It was not used for another fit. Its lower paused-route score is a real remaining limitation, not removed from the results.

A prediction factor of **1×** is perfect; **2×** means the estimate is twice the actual time or half of it. “Within 20% of fastest” instead means the chosen route takes at most 1.2 times the fastest measured alternative. Neither metric means “20% answer error.”

High percentages also do not tell the whole speed story. In the 202-case calibration-test mixture, the selected routes total 2.69 seconds versus 1.37 seconds for the measured fastest alternatives. A few expensive misses can matter more than many tiny correct choices.

### When can the saved estimator be used?

The model is bound to its data generation, feature/implementation version, and runtime settings such as FAISS thread count. This helps prevent calling an incompatible old model “calibrated” after the underlying work changes.

If no compatible fitted model is available, the engine can use analytical **work estimates**. Those are comparison units, not measured milliseconds. A changed corpus/hardware/runtime may need new measurements. Changing only the LLM provider affects a different part of latency; the DB estimator does not directly predict provider response time.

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

### Why do 50K measurements need more than 50K records?

A measurement is only one part of its evidence. We also need its row, configuration, metric, table/figure region, paper, source metadata, and any supported attribute memberships. That is why the 50K generation has 231,300 records rather than one 50,000-row flat table.

The 50,000 candidates consist of **49,750 table measurements and 250 approximate chart points**. Missing values and deliberately conflicted entries are part of the generated cases, so 50K does not mean 50K clean executable numbers.

The vector count is different again. Each of the 9,950 table rows gets a row representation that can cover its five metrics. The remaining passage/chart/figure representations bring the total to 10,200. The vectors are real embeddings of generated text, not random numeric arrays.

Using the same seed and generator version reproduces the data. A second seed provides an additional check that the operators are not only working on one fixed set of values. The generated relationships and score distributions are still artificial; this tests database behavior, not real-world scientific conclusions.

### Keeping the mock tests independent

The generator saves a separate truth file for scoring. The query runtime and LLM do not receive that file. The checker loads the truth into SQLite and uses independent queries and exact rational arithmetic where appropriate.

This independent expected-answer calculation is called an **oracle** in the test reports. It does not mean another model is deciding which database output to accept.

For the hierarchical-planning MAX example, it filters the generator’s success values by the planning field, computes the expected maximum, and compares that result with our eligible routes. Grouped means also compare contributing counts and exact values, rather than accepting a vaguely similar answer.

The mock tests bypass PDF parsing, VLM interpretation, and usually natural-language compilation. Their generated anchors/chart structures are not proof that we can interpret a real image. Real-paper QA and real chart questions test those different parts.

The latest estimator study uses captured real-corpus QA operations and separate physical coverage probes; it is not a claim that the estimator was trained or comprehensively validated on every 50K mock query.

## Dashboard and execution trace

The dashboard is designed around a natural-language input box, three initial examples, and additional examples available to browse. A user does not need to choose internal route IDs or fill in a large filter form.

The result and planner views show the answer, source evidence/crops, compiled operations, candidate routes, estimates, and observed work. They are intended to make a database decision explainable rather than hide it behind an answer paragraph.

When reading a trace, check these in order:

1. **Source and operation:** did the compiler select the right paper, metric, conditions, and population?
2. **Eligible routes:** which alternatives could satisfy that operation?
3. **Predicted cost and chosen route:** what did the estimator expect?
4. **Observed execution:** what time and record/vector work actually occurred?
5. **Answer evidence:** do the cited rows, passages, or images support the final statement?

Record/byte counters describe application-level work. They are not exact physical disk-read or cache-miss measurements. Planning itself also costs time and can exceed execution time for a very small operation.

## What works and what remains limited

| Part | Current position |
| --- | --- |
| Table evidence and arithmetic | Source-linked extraction and exact operators are implemented; numerical QA scores 95%. This does not establish 95% extraction accuracy over every stored cell. |
| Chart answering | Selected source images can be read at query time; the curated chart set scores 92.3%. Dense or ambiguous charts still fail. |
| Method/caption explanations | Implemented, but text-only RAG performs better on the tested categories. Overly narrow retrieval, interpretation, and answer review can hurt useful answers. |
| Cross-paper comparison | Multiple operations can execute, but the five comparison questions have no complete answers. Reliable source compatibility and synthesis remain weak. |
| Physical planning | Nine candidate routes are implemented and equivalent outputs are checked in replay. Workload composition keeps P05 common. |
| Estimator | Timing calibration improves predictions and preserves rankings. Better ranking after pauses remains unfinished. |
| Larger-scale testing | The 100-paper corpus and separate 50K mocks exist. Mock checks are targeted; they do not prove correctness for every possible query. |

A planner can choose the fastest implementation of a wrongly compiled request. A synthesizer can also misread correctly retrieved evidence. Those are different failures, which is why we keep source selection, operation correctness, route choice, and final-answer grading separate.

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

### Running the same mock question through the CLI

With the published mock generation restored, the same natural-language interface can open it explicitly:

```sh
uv run evidence ask "In fictional study 0, what is the maximum success rate among configurations with hierarchical planning?" --descriptor data/revamp/mock-attributes-5101/50000/searchable.json
```

This is a way to try an end-to-end mock question. It is separate from the saved typed-operator oracle score above; we do not present that score as a natural-language benchmark.

### Existing data, rebuilding, and reproducibility

The active descriptor normally resolves through `artifacts/revamp/active.json` to the published real corpus. The descriptor points to its local RocksDB/FAISS generation and source artifacts. The mock descriptor opens a separate generation; it does not merge fictional evidence into the real corpus.

For ingestion, the main stage driver is `scripts/ingest_corpus.py`, with `prepare`, `ingest`, and `publish` phases. It expects saved/pinned input sources and preserves the pilot evidence. It is not a complete empty-checkout bootstrap command. Rebuilding layouts requires the extraction dependency extra; retraining trees requires the estimator extra.

Saved answer results and estimator results can be inspected without paying for new model calls. The [script guide](scripts/README.md) identifies aggregation, inference, publication, and verification entry points. For example, `scripts/report_estimator_choice_v2.py` renders the saved estimator report.

Completed runs are tied to saved inputs/code/model settings. A changed implementation should use a new versioned output location, rather than overwrite an old experiment and keep its old score. Publication uses checks and a ready marker to prevent activating incomplete generations. Compatibility checks protect embedding/index/model contracts, but do not establish that every scientific interpretation is correct.

## Code and further reading

| Location | Responsibility |
| --- | --- |
| `src/evidence_planner/revamp/` | Ingestion adapters, evidence schema, catalog, planner, operators, estimator, and answer pipeline |
| `src/evidence_planner/vectors.py` | FAISS access paths |
| `src/evidence_planner/revamp/web/` | Teaching dashboard |
| `scripts/` and `tests/` | Ingestion/evaluation commands and focused checks |
| `data/` and local `artifacts/` | Manifests, references, published data, and saved runs |

For details: [answer results](docs/results/accuracy-routing-v2.md), [estimator results](docs/results/estimator-choice-v2.md), [script guide](scripts/README.md), and [document index](docs/README.md).
