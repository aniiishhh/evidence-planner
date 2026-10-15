# Source-cell linking development checkpoint

October 15, 2026. The next corpus ingestion layer is implemented; the full project remains active.

The earlier five-paper pilot used a model-transcribed table and checked whether its values appeared anywhere in Docling's original cells. The corpus linker strengthens that association. A model supplies column roles, layout orientation and header depth. Code retrieves every value and configuration/context label from exact original cell indices, verifies row/column spans and metric/unit anchors, and preserves printed precision, footnotes and uncertainty text. The model cannot supply substitute measurements.

Both method-per-row and transposed task-by-method layouts are implemented. Transposed scores retain their printed scale as `source_score` when that is the supported source metric; no ratio/percent scale is inferred from magnitude. Each task/context stays a separate source reporting group. No verified experimental comparison scope is manufactured. Method identities remain source-local, and capabilities are not inherited from the reporting paper.

## Verified development behavior

- Synthetic source-cell tests cover coordinate binding, column-local units, ratio→percent and milliseconds→seconds conversion, uncertainty preservation, missing/misaligned roles, duplicate configurations, shared configuration identity across contexts, and transposed task/method relationships.
- Header depth must agree with the source's declared header rows, preventing a model from quietly dropping an early body row as a header.
- Source PDF, raw document and crop hashes are checked again before publication. Derived claims must reproduce from the stored role plan and raw source cells.
- SQLite independently checks each source group's numerical ordering and count/min/max/sum/mean across all claims and relevant agent populations. All applicable RocksDB execution paths must agree.
- A generation is built privately and published only after the independent checks pass. A deliberately failing oracle test leaves no public index.
- All 40 repository tests pass at this checkpoint.

A live two-table AgentOccam development trial accepted eight overall success-rate claims in two reporting groups, passing 92 SQL/plan checks. Other cells were retained with missing-unit or unparsed-value reasons. The source crop of the agent-strategy table was visually inspected by Codex; this is not independent human review.

A bounded model comparison on that table retained every output. After clarifying the orientation instruction, Gemma and Qwen vision identified the supported row layout. Qwen text instead proposed an extra header row; the later header-depth guard refuses that proposal. These few observations are development diagnostics, not a general model-quality ranking.

The first transposed real-paper trial was refused because Docling merged multiple values into single physical cells. The implementation does not invent a repaired grid to make that trial pass. The transposed execution path is covered by independent synthetic source-cell/SQL tests, and the broad corpus run will expose additional real cases and failures.

## Running the corpus stage

```sh
uv run python scripts/link_corpus.py --inventory-only
uv run python scripts/link_corpus.py --workers 2
```

The current deterministic inventory selects 438 result/score/accuracy-like tables across all 100 papers, out of 916 raw tables. All skipped tables remain in `artifacts/table-inventory-corpus.json`; selection uses source captions and numerical-cell presence, never expected answers. Work is ordered by paper in round-robin batches, with explicit-unit tables first within each paper.

`--max-tables` and `--paper` support bounded development runs. `--vision` uses source crops with the same source-cell contract; raw Docling geometry still cannot be silently repaired. Successful jobs resume from source/configuration-keyed caches. Provider replay, stage replay and fresh inference are distinguished. The exact implementation snapshot is retained with each configuration. `--retry-errors` is explicit; malformed or failed model outputs remain recorded.

The role-processing report is `artifacts/table-linking-corpus.json`. A completed, independently checked published subset is described by `artifacts/automatic-corpus.json`; its detailed run report is versioned under the cache directory. Processing coverage is not extraction recall or source truth. Broad corpus results and final held-out source-quality evaluation remain separate from this development checkpoint.
