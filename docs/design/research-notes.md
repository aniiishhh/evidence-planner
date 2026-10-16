# Research notes and evidence

> **Historical design record.** This file preserves planning decisions and earlier checkpoint statements. For current behavior, results and remaining work, start with [the handoff](../AGENT_HANDOFF.md) and [implementation status](../implementation-status.md). Do not treat old “next step” text as a new instruction.

Checked October 14, 2026. Primary sources below informed the plan. This was a design/feasibility review, not a reproduction of research-paper results.

The subsequent [first-step review](../pilot/first-step-results.md) selected and downloaded five pinned papers, audited a bounded set of source claims and added executable SQLite reference checks. See its source table for exact versions/pages and [the expanded methods/cost specification](../pilot/query-methods-and-costs.md) for all seven relevant Q&A strategies and additional variants. Earlier statements below about unrun physical benchmarks and inference remain true; the new SQL fixture is explicitly a reference checker.

The [plan critique](plan-review.md) makes ChartQA evaluation and a bounded DePlot baseline explicit, documents AxCell/ACORN research roles, and records the user's agreement to independent sample review. The ChartQA repository, official DePlot model card and AxCell implementation were checked for inputs/runtime assumptions. These remain planned experiments; no new extraction, inference or planner run occurred during the critique.

## Documents reviewed

The two-page project proposal already emphasizes typed comparisons, coverage, real PDFs, FAISS/RocksDB and performance evaluation. The 51-page ChatGPT Q&A expands the storage/search distinction, synthetic data rationale and possible access paths. It also recommends embedding method text. Its invented examples and timings are explanatory only.

The Q&A's final hybrid example correctly warns that vector top-k cannot establish all methods satisfying a semantic condition. The implementation needs a concrete strict/approximate contract to make that warning actionable. The revised plan adds a score-ordered verification alternative and explicitly limits any exactness claim to a fixed predicate policy.

## Storage and vector search

- [FAISS index types](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes): exact Flat search and non-exhaustive index alternatives. Implication: do not estimate Flat search cost as proportional merely to the number of returned candidates. Normalize vectors for cosine ranking through inner product.
- [FAISS per-query parameters and selectors](https://github.com/facebookresearch/faiss/wiki/Setting-search-parameters-for-one-query): the Flat/IDSelectorArray combination has a specialized subset-search path. Implication: benchmark the actual pinned index/selector/wrapper combination and preserve its position-to-entity mapping.
- [RocksDB basic operations](https://github.com/facebook/rocksdb/wiki/Basic-Operations), [column families](https://github.com/facebook/rocksdb/wiki/Column-Families), [prefix seek](https://github.com/facebook/rocksdb/wiki/Prefix-Seek): support the design of application-managed access paths and consistent record/index updates. They do not provide a ready-made planner coordinating FAISS.
- [RocksDict](https://github.com/rocksdict/rocksdict), [binding reference](https://rocksdict.github.io/RocksDict/rocksdict.html): a candidate Python binding with raw bytes, batches and snapshot features. Packaging and required feature combinations still need testing on the implementation machine. Do not assume generic C++ APIs all exist identically in Python.

Context7 was used to check the official FAISS and RocksDB documentation. No package installation, index build or runtime benchmark was performed in this review.

## Related database research and how to use it

| Primary source | Relevance | Boundary for this project |
| --- | --- | --- |
| [ACORN, SIGMOD 2024](https://arxiv.org/abs/2403.04871) | Joint vector/attribute search; motivates testing filtering and vector-space relationships. | Related work, not an algorithm we have reproduced or a reason to claim hybrid search is new. |
| [Palimpzest, CIDR 2025](https://www.vldb.org/cidrdb/papers/2025/p12-liu.pdf) | Declarative AI processing with cost/time/quality tradeoffs. | Inspiration for physical alternatives and explicit objectives, not a dependency to hide our optimizer inside. |
| [DocETL, VLDB 2025](https://www.vldb.org/pvldb/vol18/p3035-shankar.pdf) | Complex document-processing rewrites and evaluation. | Supports treating extraction quality as an independent problem; a full agentic rewrite framework is out of initial scope. |
| [QUEST, VLDB 2025](https://arxiv.org/abs/2507.06515) | Reducing costly extraction through indexing and instance-aware execution. | Motivates selective model work and measuring inference separately. Our initial extraction is mostly offline. |
| [LOTUS semantic operators](https://arxiv.org/abs/2407.11418) | Declarative semantic operations and explicit reference behavior for optimization. | Helps specify semantic predicates. Exact execution against frozen labels is distinct from human semantic correctness. |
| [Filtered ANN analysis, 2026 preprint](https://arxiv.org/abs/2602.11443) | More recent study of filtering strategies and index behavior. | Useful secondary experimental reference; its findings cannot be presumed to transfer to our data or hardware. |

The proposed contribution is an implementation and empirical study of evidence-scoped execution and cost-based access paths over research results. Do not claim a new general-purpose optimizer, a new ANN algorithm, or universal semantic completeness. Paper-specific speedup claims were not adopted as project expectations.

## Extraction, data collection and evaluation resources

- [Docling document representation](https://github.com/docling-project/docling/blob/main/docs/concepts/docling_document.md): structured tables/text/pictures plus provenance and layout where available. Preserve raw extraction and source locations before canonicalization. It does not guarantee correct experimental settings or table interpretation.
- [AxCell, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.692/): a closely related result-extraction task and annotated research-paper datasets. Useful for understanding labels and error types; adaptation and availability checks would precede using its data in our agent-paper evaluation.
- [ChartQA](https://github.com/vis-nlp/ChartQA): provides chart images, questions and underlying tables, allowing a bounded chart extraction/QA check. The authors note annotation noise. It is an auxiliary test, not a substitute for scientific-paper charts or hybrid planner workloads.
- [WebArena](https://arxiv.org/abs/2307.13854), [ToolBench/StableToolBench](https://github.com/OpenBMB/ToolBench), [SWE-bench Verified](https://www.swebench.com/verified.html): candidate corpus anchors. Benchmark variants and evaluation protocols must remain distinguishable; percentages are not automatically comparable across tasks.
- [arXiv API terms](https://info.arxiv.org/help/api/tou.html): follow current access requirements during collection; cache metadata and PDFs, preserve versions and source URLs. There is no completed 100-paper selection yet.

## ASU Voyager findings

Sources: authenticated [Voyager catalog](https://voyager.rc.asu.edu/profile?tab=llm-access), [ASU LLM API documentation](https://docs.rc.asu.edu/ai/api), [Verdicts documentation](https://docs.rc.asu.edu/ai/api/verdicts), and an authenticated `GET /v1/models` using the existing environment configuration. No secrets or private usage logs are included here.

Chrome initially displayed a blank existing Voyager tab. A fresh Chrome tab loaded correctly. Inspected Overview, LLMs (including the expanded list), Embedding, Image, Video and Speech. Setup, Keys and usage controls were not needed for catalog inspection.

The portal advertised 45 models across 36 language, three embedding, two image, one video and three speech models. The API returned 48 entries, including deprecated IDs and family endpoints. The lists differ in membership as well as count. For example, the API lists `qwen3-vl-32b` while that family did not appear in the expanded portal language list. Treat successful runtime requests as the final capability check. No embedding, chat, image or Verdicts inference was run.

| Role | Observed catalog candidates | Recommendation |
| --- | --- | --- |
| Text embeddings | `qwen3-embedding-4b` (2,560 dimensions), `qwen3-embedding-8b` (4,096) | Start with 4B; compare retrieval quality on development data before upgrading. |
| Multimodal embeddings | `qwen3-vl-embedding-8b` | Optional later experiment with its own compatible query/index inputs. Catalog description advertises images, but generic vision flag is false; verify the actual request interface. |
| Figure/table extraction | `qwen3-vl-32b`, `gemma4-31b-it`, `qwen36-27b` | Small labeled bake-off. Favor correct fields, units and abstention over model size. |
| Typed query translation | `qwen36-35b-a3b`, `gemma4-31b-it` | Catalog advertises schema support; validate returned query structures in code. |
| Hard text interpretation | Larger reasoning models including GLM families | Escalate only if a measured error warrants extra latency. |
| Semantic yes/no predicate | Voyager Verdicts API | Potential typed evaluation interface; assess correctness and calibration on human labels. |
| Dedicated reranker | None listed in the inspected API model modes | Do not assume a reranking endpoint exists. Test alternatives only if justified. |

The `qwen3-vl-32b` family metadata maps reasoning effort `none` to `qwen3-vl-32b-instruct` and higher levels to a thinking variant. Record both requested and resolved model IDs where available. Current catalog membership does not prove that every endpoint accepts our required image/schema request format.

Image generation (`flux-2`, `qwen-image-21`), video (`wan-2-2`), and speech endpoints were present but have no necessary role in the core engine. The portal says gateway usage is free and dollar figures are indicative. This does not establish unlimited throughput, permanent availability, or HPC allocations.

ASU documentation confirms an OpenAI-compatible gateway at `https://openai.rc.asu.edu/v1` and a model-list endpoint. Verdicts is a separate typed API with probability/confidence outputs and limitations for legacy keys. Do not rotate a working key just to follow an example; inspect compatibility first. Retry limits and endpoint-specific formats belong in the implementation pilot.

The existing credential authenticated the read-only model-list request. OpenRouter credentials were not tested or used. No Slurm/cloud jobs were submitted, allocations consumed by jobs, or remote settings changed.

A credential-free API catalog snapshot is saved beside these notes as `voyager-model-catalog-2026-10-14.json`. It records availability metadata, not benchmark results or tested recommendations.

## Remaining unknowns

1. Actual extraction quality and compatible-result density across the selected 100 papers.
2. Which model is most accurate/fast for our specific extraction and translation tasks.
3. Endpoint rate limits, latency under load, model retirement and reproducibility constraints.
4. RocksDB binding/platform behavior and the exact FAISS selector support of the pinned build.
5. Local hardware headroom and whether competing plans exhibit meaningful cost crossovers.

These are milestone-1 experiments. They do not require more product-scope decisions before starting the pilot.
