# Geometric source-table recovery and publication

The live automatic corpus now has **1,720 observations across 51 papers and 349 source reporting groups**. The six development regions that previously had no published rows contribute 363 observations. The 1,357-observation generation remains intact at its original path. The new generation passed **18,025 independent SQLite/physical-plan checks**; those checks establish execution on its records, not source interpretation accuracy.

| Source region | New observations | Configurations | Unit/context treatment |
| --- | ---: | ---: | --- |
| WebArena Table 2 | 24 | 8 | Separate SR/SRAC/SRUA; printed success scale unresolved |
| SteP Table 2 | 9 | 9 | Training trajectories remain configuration metadata; scale unresolved |
| VisualWebArena Table 3 | 80 | 20 | Four result columns; merged model/input fields and joint backbones retained |
| WebVoyager Table 1 | 112 | 7 | Two website-header blocks; printed uncertainty terms retained |
| Agent-E Table 2 | 96 | 4 | Success, failure types, successful/failed-task times and call components stay distinct |
| AgentOccam Table 4 | 42 | 6 | Tokens per step, with the denominator preserved |

The new records include 65 success measurements on an unresolved printed scale. They are indexed with an explicit scale-specific metric ID and factor one. Fractional-looking values do not become ratios, and percent-looking magnitudes do not become percentages. Ratios are converted only when a source label explicitly establishes that unit. Numerical query inputs and natural-language requests preserve this distinction.

## Recovery method

Original PDF words and horizontal vector rules supply numeric rows, repeated numeric columns and ruled metadata bands. Word IDs, geometry, PDF hashes and parser configuration remain bound together. Entire PDF cell-line groups preserve long method names and citations. A unique metadata line can be shared within its ruled band; missing values never inherit from a neighboring band. Printed text spanning two backbone columns is retained as a joint source field rather than copied into a different model's row.

Header recovery keeps multiline names such as Google Flights and Shopping Admin. Spanning metric titles remain section context. Reused website axes can carry into a later metric section at the same column positions, with that inheritance recorded. Sparse/ambiguous numeric clusters remain unassigned rather than being silently completed. This method is bounded to recoverable ruled layouts; it does not establish general table-extraction recall.

The vision/full-table transcription attempts remain preserved. An exploratory PyMuPDF `find_tables` [inventory](table-finder-development-inventory-v1.json) also retained merged or partial grids. The new path asks a model only for a compact role decision over captions, headers, section titles and printed metadata, excluding numerical result cells and all QA questions/answers.

The compact role-contract attempts exposed additional model mistakes: incomplete root objects, section-owner guesses that named a metric, and configuration rows mislabeled as conditions. Original responses and failed runs remain in the source cache and durable run records. The final contract and explicit source-consistency rules retain the original model roles beside each repair. Declared method axes and literal human baselines supply configuration identity. A condition section's owner must match exactly one method explicitly printed in that table's section title. Agent-E's condition rows thereby reuse its actual configuration without inheriting its architecture into the baseline rows.

## Publication and user-facing checks

The [verified publication record](geometric-publication-2cb14f7a3408beb0-v1.json) binds the original dataset, source-role/grid report, compiler implementation, new dataset bytes and execution verification. Publication builds a fresh index, checks it, then updates the local descriptor. Old indexes and descriptors are retained. Repeating publication against the running server uses a genuinely read-only RocksDB handle and repeats verification without opening another writer. Dataset JSON and descriptors are written atomically.

Source evidence retains original labels, source tokens, printed precision, uncertainty, source crops and hashes. Crop serving refuses bytes that no longer match their published hash. Method settings remain available in expanded evidence while result headings use shorter source labels.

The live API/browser check executes a natural-language WebArena request against a new reporting group, returns the printed values 14.41, 11.70 and 8.75 with a **printed scale** label, and opens the original table crop. An explicit percentage request is refused before inference because its source unit is unresolved. Three examples remain visible; query settings remain collapsed. Numerical/hybrid, authored-text vector and reuse v1 calibration bindings all remain active. This corpus update does not refit those models or add a new speedup claim.

All **97 pytest tests**, Ruff and JavaScript syntax checks pass. New tests cover source-grid translation, repeated headers, joint metadata isolation, condition-owner joins, unknown-owner refusal, literal scale/denominator handling, live-writer/read-only verification, source-crop tampering and scale-preserving language translation.

## Reproduction and remaining evaluation

```sh
uv run python scripts/ground_source_tables.py
uv run python scripts/recover_geometric_tables.py --roles
uv run python scripts/publish_geometric_tables.py --activate
uv run evidence serve --warm-ann
```

The [repair protocol](../evaluation/pdf-grid-source-repair-protocol-v1.json) freezes the current source-only rules and model settings before any use on evaluation sources. The six regions are a selected development stratum; the recovered-cell count is not an independently measured accuracy rate. Remaining work includes method-to-text links, source annotations, final held-out source QA, range/difference operations and final end-to-end comparisons/reporting. Optional human review does not block those steps.
