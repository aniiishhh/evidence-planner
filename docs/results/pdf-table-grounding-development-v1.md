# PDF-word grounding for damaged table grids

The development check retains **75 source-grounded candidates across three of six difficult tables**. The existing automatic query index still contains none of the requested regions' rows; these new candidates remain separate and are not QA references or an extraction-accuracy score.

| Development source region | Candidates passing current checks | Source-unit treatment |
| --- | ---: | --- |
| WebArena, printed Table 2 | 24 | Printed success scale unresolved; no percentage conversion |
| SteP, printed Table 2 | 9 | Printed success scale unresolved; fractional magnitude never implies a ratio |
| AgentOccam, printed Table 4 | 42 | Tokens per step, explicitly anchored in the source caption |
| Agent-E, printed Table 2 | 0 | Mixed sections and request/validation failures retained |
| VisualWebArena, printed Table 3 | 0 | Structural/model failures retained |
| WebVoyager, printed Table 1 | 0 | Repeated-header/model failures retained |

## Grounding and validation

PyMuPDF extracts the full page's words before selecting the recorded table rectangle. IDs bind the PDF SHA-256, page and page-word ordinal; token packs additionally bind the library version, extraction flags, original coordinates and content hash. Selecting a different crop does not renumber its overlapping words. Whole-word centers select membership; boundary overlaps are recorded separately. Rotated or non-default crop-box pages are explicitly refused until their transforms are supported.

Models propose roles using word IDs and the original source image. They cannot supply replacement labels or numerical strings. Code reconstructs printed values, precision and uncertainty from the selected PDF words. Input-specific JSON-schema enums constrain every reference. Basic geometry checks reject row/column mismatches, headers below values, wide mixed headers, duplicate value references, unknown IDs and explicit metadata columns such as training trajectories. Unassigned numeric words remain visible; they can be metadata rather than missing results.

Metric proposals need literal source anchors. An unknown metric can use a unique literal header/caption metric, with its basis recorded; conflicting anchors remain unknown. Token denominators stay distinct: per step and per action cannot collapse into the same unit. Caption units cannot silently migrate into a different metric. These are conservative structural checks, not independent verification of method identity, merged configuration inheritance or scientific comparability.

## Preserved development attempts

Three Qwen layout-contract attempts and a bounded Gemma pass on two difficult tables are retained. Early unconstrained references returned text instead of IDs. Later contracts exposed padding-array mistakes, combined headers, reused source tokens, metadata-as-result errors and timeouts. The initial 42 Qwen AgentOccam token matches were rejected after the mixed-header check; the Gemma candidates retain separate site headers. This is source-only development, not a general model ranking.

The revalidation selector favors the largest distinct candidate set passing the current checks, then fewer refusals and lexical run ID. No QA questions, task annotations or reference answers enter ingestion. This development selection is explicit and must be frozen before evaluating new sources; it is not a held-out accuracy claim.

The current [validation ledger](pdf-table-validation-development-9ce0f5aa5baa2881-v1.json) binds every input attempt and the validation implementation. Earlier ledgers preserve intermediate outcomes. Original attempts retain proposals and refusals; raw provider requests/responses and available implementation snapshots remain in the local content cache. A separate cache-only diagnostic records three Qwen read timeouts with no saved response to replay. No new network requests were made by revalidation or that diagnostic.

## Reproduction and remaining work

```sh
uv run python scripts/ground_source_tables.py
uv run python scripts/interpret_grounded_tables.py
uv run python scripts/interpret_grounded_tables.py --model gemma4-31b-it --paper 2410.13825v2 --paper 2407.13032v1
uv run python scripts/validate_grounded_layouts.py
```

The corpus manifest, pinned PDFs and completed Docling extraction are prerequisites. Cached attempts are reused; revalidation performs no inference. A changed implementation creates a separate generation rather than replacing old evidence.

Context/configuration validation and typed publication still need work, especially unresolved scales and composite units. Numerical source references and the final question evaluation remain pending. Human review is optional; no human approval is required to continue automated or agent-reviewed source checks. The live corpus, frozen planner models and prior planner benchmarks were unchanged by this development experiment.
