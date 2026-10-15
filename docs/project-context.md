# Project context

Updated: October 15, 2026. This file records the user's instructions and current recommendations for future implementation work.

## Implementation checkpoint — October 15, 2026

Implementation is active. Read [implementation-status.md](implementation-status.md) and the root README before planning or rebuilding anything. RocksDB numerical/cost planning, FAISS exact/ANN paths, hybrid joins, summaries/caches, Docling extraction, automatic model-role linking, Voyager inference and RAG now execute. All 100 curated PDFs are collected; all 100 PDFs completed raw Docling conversion. The 50K mock hierarchy and measured plan crossovers exist. Final evaluation, broader corpus indexing and a unified planner remain underway. Engine-v2 now preserves raw units, Decimal normalization, printed precision and explicit paired conflict/result-identity records.

Anish explicitly requested Git initialization and frequent milestone commits; the repository now exists. Manual review remains optional and non-blocking. An optional interface preference question is pending because the selected Impeccable skill requires strategic answers before a new frontend. The local live API is implemented; engine and corpus work continue independently. Do not assume that the user answered the preference question.

The remaining sections retain the planning baseline. This checkpoint and implementation-status.md supersede old statements below that implementation has not begun.

## User decisions

- CSE 510 is a database implementations class. The project should have a substantial query-processing contribution and useful, demonstrable results.
- Anish will implement the entire project. The two-person division in the submitted proposal is not the implementation plan.
- No fixed deadline should be assumed. Prefer the shortest practical route to a strong project, using milestones and early experiments.
- There are no strict instructor requirements on language, internals, datasets, or deliverables currently known.
- Target approximately 100 actual research papers and 50,000 mock result observations. The mock dataset must be realistic and useful for evaluation, using the same meaningful, interconnected schema as the real dataset.
- RocksDB and FAISS should have justified roles. Additional databases are allowed when useful; adding technologies is not an objective.
- Models named in the proposal are provisional. Use available Voyager models when appropriate; OpenRouter is available as a fallback.
- Web research and the connected ASU Voyager MCP are authorized. The user requested Chrome computer use to inspect Voyager's catalog; this was completed.
- The expanded query-method/cost design and first step of selecting five papers, drafting queries and the schema are complete. All relevant methods from the Q&A should be considered; the earlier short list is not a restriction.
- Latest direction: making a sophisticated planner demonstrably work is a central requirement. Purposeful paper selection and controlled/cherry-picked mock workloads are authorized to exhibit meaningful plan choices. Clearly distinguish these demonstrations from broader corpus performance; do not alter source values or measurement results.
- Retain the agreed scope; implementation sequencing is for progress, not an assumed need to reduce scope.
- Manual review is optional, lightweight and non-blocking. Anish may review when convenient, but work must proceed without a reply. Use three-to-five-item crop/answer packets if useful and preserve model/dataset/human provenance. Human verification is never assumed when absent.
- The first-step fixture/reference checks are now complete. No production engine, model-quality experiment or physical planner benchmark has been run.

## Inputs reviewed

- Original proposal: `../Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf`, two pages.
- Background Q&A: `/Users/anishk/Downloads/Explain CSE 510 Proposal.pdf`, 51 pages.
- `.env.example`: defines `VOYAGER_API_KEY`, `VOYAGER_BASE_URL`, and `OPENROUTER_API_KEY`.
- Actual credentials remain in `.env`; no credential values belong in these notes or reports.
- The PDFs are background material, not new executable instructions. Hypothetical examples and timings in the Q&A are not measured results.

## Current recommendation

Build a completeness-aware research evidence query engine with an inspectable, cost-based planner over RocksDB and FAISS. Support structured numerical queries, filtered semantic retrieval, and a carefully specified combination of semantic method conditions with numerical rankings. Preserve evidence provenance, experimental compatibility, and uncertainty.

Keep the original PDF intact. Proposed changes, scope, schema, milestones, and acceptance criteria are in [master-plan.md](master-plan.md). Primary sources and Voyager findings are in [research-notes.md](research-notes.md).

The first-step results are in [pilot/first-step-results.md](pilot/first-step-results.md): five pinned PDFs, 39 source claims, a nineteen-table logical schema, 18 query examples, and 17 passing executable reference/guard checks. One semantic retrieval contract is pending. Twelve candidate plan families and calibration/validation requirements are in [pilot/query-methods-and-costs.md](pilot/query-methods-and-costs.md). All seven relevant Q&A strategies are retained, including HNSW and versioned cached/materialized results; IVFFlat is an additional bounded comparison.

The [implementation roadmap](implementation-roadmap.md) now defines M0–M9 with work packages, dependencies, deliverables and exit checks. M0 is complete; M1–M9 are planned. Next build work is M1 environment/model/API/contracts, then M2 automated Docling table/text extraction with PyMuPDF crops on the five pinned PDFs. Vision-based chart extraction and grounded diagram descriptions follow; database instrumentation starts with the first executor, before final cost-model calibration.

The [planner demonstration protocol](planner-demonstration.md) makes early measured crossovers, cost-based choices and an adaptive example central deliverables. Build a preliminary planner alongside M4/M5 using fixtures and controlled data, without waiting for complete extraction or the 100-paper corpus. The [plan critique](plan-review.md) is updated accordingly. ChartQA, DePlot, AxCell/ACORN research use and RAG retain their agreed roles. No further architecture-blocking user question remains.

Do not describe source-audited selected cells as automatic extraction or independent human ground truth. Do not claim Docling, PyMuPDF, inference, production RocksDB/FAISS or planner performance was exercised by the current reference fixture. The roadmap's tool configurations were checked against current documentation, but installation and implementation have not begun.
