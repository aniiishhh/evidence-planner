# M2a: dependency audit and migration ledger

Current cutover (2026-10-18): the default CLI uses `revamp/grounded_runtime.py` and the separate `revamp/http.py`. Active resources, contracts, accounting and semantic operators do not inherit `PilotAPI`. Only `/api/run` and `/api/interpret` accept queries in the new server. Historical dispatch and its specialized endpoints require explicit legacy startup. The active corpus is composite-units-v2; new aligned capability mocks have separate descriptors. The default CLI `ask` also uses EvidenceAPI; its old text RAG path is explicit `--legacy`. No frozen source/publication helper was deleted. Current compiler fixes live in the new revamp modules; active numerical/vector execution does not call the old answer/dispatch chain. Numerical intent uses two typed translations and prose support uses source/span IDs. Source-unit normalization and its publisher are new isolated code; the old table-unit parser is retained only for frozen reproduction. Shared canonical/vector/source readers remain useful infrastructure. No frozen source/publication module was deleted. The dependency inventory below is historical.

M7 cutover update (2026-10-17): the default `serve` entry now activates `artifacts/revamp/active.json` and the new `revamp/{query,runtime}.py` dispatcher/UI. Prior server branches are accessible only with `--legacy`; they remain necessary for historical replay/tests. No whole legacy module or ignored source data was deleted. M6-bound files and old calibration stay unchanged. The audit below is historical; its statements about activation describe M2a/M6, not the current app.

Recorded 2026-10-17 on `revamp/evidence-ingestion-pilot`. **Audit complete; no legacy code or data deleted and no runtime switch performed.** Continue according to the [revamp milestones](revamp-plan.md). M3–M6 now provide isolated source/context, table/figure staging and a published three-paper RocksDB/FAISS generation. **Stopped before M7**. The old audit snapshot remains historical; new publication does not activate the app or retire its callers.

## What was actually checked

[The static snapshot](../data/revamp/contracts-v1/dependency-audit.json) records **157 Python files and 56 source modules**, including function-local imports, reverse import references, definition line numbers and file hashes. It also captures UI API-call sites, the three baseline data descriptors and five cost-model snapshots. Fifteen source/script files occur in those frozen cost models' implementation bindings; all checked hashes match. The counts describe this checkpoint, not future added files.

Manual review followed `pyproject.toml` → CLI → `server.serve`/`ExperimentAPI`, the UI's interpret/run/table-run/answer calls, model activation, the mixed evaluator, and source/vector build helpers. The audit did not start a browser/server or run model inference. Static imports do not prove runtime reachability; JSON paths, shell invocations and historical replay scripts also matter. A file with zero incoming Python imports is not automatically dead.

The active app currently has distinct paths:

- `/api/interpret` and `/api/run` resolve and execute typed numerical/semantic/hybrid requests.
- `/api/table-run` uses source-table composition with its own interpretation/runtime adapter.
- `/api/answer` calls `MixedEvidenceAnswerer`, which retrieves text and region units and can read a figure at question time.
- `evaluate_mixed_answering.py` constructs `MixedEvidenceAnswerer.from_workspace` directly. Its score is not a full dispatcher/optimizer evaluation.

The revamp must bring these under a shared evidence dispatcher. It must not silently retain the old answerer as the primary route while displaying a new planner diagram.

## Source-code decisions

All entries below are **future migration work**, with the retirement milestone stated. No entire module was proved safely deletable at this checkpoint.

| Existing component | Audited dependency/evidence | Decision and replacement | Safe retirement point |
| --- | --- | --- | --- |
| `ingestion.py`, `pdf_tokens.py` | CLI, extraction scripts and source-linking code use these; crop transforms refuse unsupported rotation/crop-box cases | Keep raw Docling conversion, source hashes, crop transforms and words. Add `revamp/source_adapter.py` for context/region assembly | M3; replace a heuristic only when its source cases are covered |
| `grounded_tables.py`, `grid_roles.py`, `geometric_tables.py`, `grid_publication.py` | Recovery/publication scripts and geometric tests depend on them; these are not unused just because the server does not import them | Reuse anchoring/grid recovery. Introduce `revamp/table_interpretation.py`; retire overlapping source-role guesses from the active path | M4 after row/header/condition checks; preserve replay on baseline branch |
| `provider.py`, `metadata_response.py` | Voyager clients and bounded extraction pilots rely on request caching/response checks | Keep transport and formatting checks; new prompts/settings/provenance in revamp adapters. No credentials in artifacts | M4–M5; no default second-model sweep |
| `models.py`, `storage.py`, `readonly_store.py` | Broad CLI/server/operator/test dependencies; `models.py`/`storage.py` are frozen-code-bound | Keep legacy behavior intact during migration. Implement versioned canonical records and exact decimal access in `revamp/store.py`/`numeric_access.py`; share safe low-level patterns rather than silently changing old contracts | M6/M8; old code can be archived after new default/replay boundaries are documented |
| `text_indexing.py:text_records` | Current implementation slices text into 1,100-character windows with 100-character overlap; `build_text_index` and `atomic_json` have many other callers | Replace primary chunk selection with section/paragraph/token-bounded context. Keep embedding batching/resume/publication utilities and JSON helper; use `revamp/representations.py` | M3/M6; do not delete the whole module to remove one chunking function |
| `evidence_units.py:unit_records` and `build_evidence_units.py` | Mixed answerer/tests/build script use region-level text/grid records | Replace primary searchable units with contextual rows, chart series and supported figure descriptions; keep parent regions and provenance | M4–M6 after complete record/vector mappings work |
| `vectors.py`, `vector_metadata.py` | Runtime, source QA, mock/index builders and vector tests depend on these; vector code is frozen-bound | Preserve exact/ANN mechanisms and generation checks; add an adapter for new evidence metadata and new immutable vector generations | M6/M11; same dimension never licenses old record mappings or calibration |
| `planner.py`, `executor.py`, `engine.py`, `hybrid.py` | Shared CLI/server/benchmarks; several are frozen-bound | Keep useful scan/posting/ordered/vector/join algorithms and work counters. New schema/decimal adapters and eligibility in `revamp/dispatcher.py` and `revamp/numeric_access.py`; new costs in `revamp/costs.py` | M7–M11; no alteration of old measurements or forced route quotas |
| `analytical_*`, `reuse*` | Analytical facade, cached/summary execution and corresponding studies/tests are active dependencies | Reuse validity/arithmetic/cache patterns; add grouped/distinct/projected execution incrementally. Legacy cache entries cannot cross generation/query/policy boundaries | M8/M11; retain variants only when correct and useful |
| `natural.py`, `language.py`, `source_table_runtime.py` | UI/server and source-QA/rebuild tools use separate natural-language and table flows | Consolidate population/entity resolution and operation compilation in `revamp/query_resolution.py`; retain citation/condition safeguards | M7 after generic questions resolve without table IDs and equivalent requests reach the same dispatcher |
| `answering.py`, `evidence_retrieval.py`, `grounding.py`, `answer_scoring.py` | Server and mixed evaluator use the answerer; retriever/calibrator/tests remain dependencies | Keep source quote/citation support and useful exact retrieval; make synthesis downstream of planner evidence. Retire default question-time visual interpretation/whole-unit routing as the normal evidence source | M7/M9; missing ingestion returns qualified evidence or clarification, not hidden old-corpus fallback |
| `source_table_catalog.py`, `source_table_planner.py`, `source_answers.py`, `source_references.py` | Source-table runtime/replay and validated annotation bundles depend on these | Adapt valid source-local selection/identity ideas; keep historical source references separate from new inference inputs | M7/M9; remove duplicate active selection only after source equivalence checks |
| `charts.py`, `figures.py` | ChartQA/DePlot/scientific-chart and figure scripts call these; existing reports rely on them | Keep as historical comparison/replay tools. New ingestion interpretation lives in `revamp/figure_interpretation.py` | M5/M12; do not rerun old comparisons or add them as compulsory ingestion stages |
| `method_links.py`, `method_policy_runtime.py`, `corpus_linking.py`, `table_linking.py` | Source/configuration and semantic-policy adapters/tests use these | Reuse evidence ownership/unknown-state safeguards; regenerate policies over new configuration/assertion IDs | M7/M11; old true/false/unknown labels are not transferable by method name |
| `datasets.py`, `realistic.py`, `build_realistic.py`, `embed_mock.py` | Physical studies, CLI/rebuild and tests use the current generators | Reuse seed/nesting/integrity machinery; new canonical row/series/text templates in `revamp/mock_data.py` | M10; old description-only data remains historical |
| `server.py`, `cli.py`, `web/app.js` | Console entry point and UI explicitly select several endpoints/descriptors | Add one generation-aware dispatcher entry and keep the NL UI. Delete default pilot-descriptor fallbacks and duplicate UI dispatch selection after new integration works | M7/M12; no current API/control deletion |
| Evaluation/build/demo scripts and tests | Many scripts are external entry points despite no Python callers | New end-to-end evaluator must use the same API/dispatcher as the UI; old mixed scorer becomes historical. Keep meaningful regressions; remove duplicate active runners/controls once replacements pass | M9/M12; update docs/examples together |

At M2 these replacement filenames were reserved responsibility boundaries. M3 implements `revamp/source_adapter.py`; M4/M4a implement `table_extraction.py`/`reliable_tables.py`; M5 implements `figure_extraction.py` (the earlier reserved name was `figure_interpretation.py`). M6 adds `representations.py`, `store.py`, `embeddings.py` and `publication.py`, reusing existing Voyager/FAISS mechanisms without changing their frozen implementation. Exact source-column numerical keys currently live in `revamp/store.py`; broader `numeric_access.py` operators remain future work. The new descriptor is `data/revamp/searchable-pilot-v1/manifest.json`, separate from the future app-active descriptor. Current legacy callers still require their existing modules; no new deletion is justified yet.

## Data, model and artifact decisions

| Existing data/artifact | Treatment |
| --- | --- |
| Pinned PDFs, original Docling JSON/grids/words/crops and M1 cohort | Keep immutable source inputs. Re-render only inadequate regions; preserve original source/version links |
| `artifacts/automatic-corpus.json` → `data/indexes/automatic-corpus-2cb14f7a3408beb0` | Baseline numerical corpus. Preserve; new pilot gets a separate generation and descriptor |
| `artifacts/semantic-corpus.json` → `data/indexes/corpus-text-acc5cf848e3c7873` | Preserve 100-paper text baseline. New representations require a new generation; do not overwrite `records` or reuse old offsets |
| `artifacts/evidence-units-corpus.json` → `data/indexes/evidence-units-text-f1bef0eb141772cf` | Preserve region-unit baseline and reports. Retire from default answering after new rows/series/figure representations are active |
| `data/indexes/pilot-v2`, `mock-v2-911`, generated mock JSON/vector files | Historical fixtures/scale data. Regenerate aligned mock canonical records and embeddings later; verify references before archiving large derivatives |
| `artifacts/evaluation/{v1,vector-v1,reuse-v1,analytical-v1}` and source-table calibration | Keep old weights/results bound to old implementation/data. Build separately named revamp calibration and activation files in M11 |
| Semantic policy files, P11/P12 entries, source-table catalogs and statistics | Old generation/policy identity is incompatible with the revamp by default. Rebuild for new records; never silently inherit labels, summaries, counters or recall claims |
| Voyager/embedding caches | Preserve caches. Reuse only exact request/content/settings/model-compatible entries; changed text, caption context, schema or model requires a new entry |
| Old QA/references/raw responses and reports | Keep versioned historical evidence. Do not pass answer labels, categories or source-region scoring hints into ingestion/query inference |
| Redundant renders, temporary outputs and superseded build directories | Removal candidates only after reachability/replay checks and replacement verification; these are not approved deletion lists based on age/name |

## New generation layout and activation contract

Reserve these paths; **do not create a ready generation or switch the app during M2**:

```text
data/revamp/generations/<role>/<content-generation>/
  canonical.jsonl
  rocksdb/
  faiss/records.jsonl, vectors.npy, flat.faiss, manifest.json
  statistics.json
  manifest.json
  ready.json

artifacts/revamp/active.json
artifacts/revamp/calibration/<generation>/<workload-version>/
```

Roles are `pilot-real`, then explicit mock roles containing seed/scale. The active descriptor selects a **whole matched canonical/RocksDB/FAISS/statistics generation** and separate matching cost/semantic-policy versions. The same evidence row cannot point into a vector file from another generation. ANN files are optional and require their own quality/activation bindings; exact access is the initial baseline.

Generation identity hashes pinned source inputs, schema, extraction prompts/settings/model provenance, accepted records, representation and embedding settings, ordering/normalization and builder versions. The ready marker follows source/foreign-key/index membership validation, never precedes it. Descriptor replacement is atomic; readers pin one generation for a request/server lifetime. A reader must reject missing/partial/mismatched resources instead of falling back to `automatic-pilot.json`, `semantic-pilot.json` or another dataset.

Keep `qwen3-embedding-4b` initially, 2,560 dimensions, with the same query/document embedding contract and normalization. Identical embedding inputs may use existing compatible cached responses, but receive fresh source/entity mappings and index assembly. Different chunks/rows/series/descriptions require new vectors. Verify provider/served-model compatibility; a shared alias/dimension alone does not prove cached and newly served vectors are compatible. Do not re-embed correct unchanged inputs merely to call the generation new.

New generation directories are now Git-ignored in advance. Contracts, small schema fixtures and blueprint JSON remain committed. No generated files were moved there in this milestone.

## Rollback, deletion and practical cutover

1. M3–M5 build a three-paper candidate from the new contracts while the current application remains usable.
2. M6 creates and validates fresh immutable resources. Retain old descriptors and code checkpoints; do not overwrite baseline data.
3. M7 explicitly activates the three-paper development generation and connects the common dispatcher. The UI must identify its three-paper coverage. Fail closed if required files are unavailable.
4. M9/M11 validate pilot evidence/queries and fit new costs. Startup of the new runtime must not invoke old cost-model hash gates as if those weights validated the new implementation.
5. M12 makes the 15-paper pilot and labeled mocks the normal demonstration, removes obsolete active branches/controls, and updates CLI/docs/tests. Historical replay stays documented against the preserved baseline branch/commit and inputs, rather than silently running a second default application.
6. Before removing a large derived artifact, check every descriptor/replay reference, confirm a recoverable copy or pinned rebuild path, and record the action. Preserve irreplaceable source/response records. Git snapshots do not include ignored files.

Baseline source can be restored from `finish/mixed-evidence-answering` checkpoint `774f188`; the revamp's M1 selection is checkpoint `9905d64`. Retain the local ignored baseline inputs when using those checkouts. At future cutover save the active descriptor bytes/hash and runtime revision as one rollback record. If a changed reader cannot read the prior format, roll back the matching code and descriptor together. This is a rollback design, not a claim of a newly tested rebuild.

## Acceptance and stopping point

The snapshot supplies actual callers and protected-file bindings; the ledger identifies the replacement and safe milestone for each component. **No whole module is presently classified as safe to delete**, because apparent duplicates still have runtime, test or historical callers. The concrete removal targets are obsolete default fallback/dispatch blocks, old chunk/unit representations, answerer-bypass evaluation and stale generation activation—not useful database algorithms wholesale.

Future deletion must include dependency/reference checks and equivalent current regression coverage. Do not remove a failing test just to make the new implementation pass. No new database, embedding, cost fit, model call, legacy deletion or UI change occurred here. **M2a audit remains historical; M3/M4 are complete and stopped before M5.** No legacy module is newly safe to remove just because an isolated adapter exists.
