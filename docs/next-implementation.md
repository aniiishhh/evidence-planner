# Resume from this checkpoint

October 15, 2026. This is an implementation handoff, not another project plan. Continue the active project goal; do not mark it complete merely because the foundation now works.

## Current executable state

- Git main has five commits, latest `59637a5`; no remote has been configured or pushed.
- Use `.venv/bin/python` or `uv run`; Python 3.12.13, all extras installed and locked.
- Current canonical format is **engine-v2**. New primary generations are `data/indexes/pilot-v2`, `mock-v2-510`, `mock-v2-911`; reuse experiments use `mock-reuse-v2-911`. Old v1 artifacts remain untouched and current Store readers explicitly reject them.
- Automatic source subset: path is in `artifacts/automatic-pilot.json`, 32 observations across four source reporting groups. It is separate from the original manually transcribed fixture.
- Genuine pilot text index: path in `artifacts/semantic-pilot.json`, 982 chunks, Qwen embedding dimension 2560. All 100 papers have completed raw Docling conversion, but only the five-paper text index is embedded so far.
- Full corpus: `data/corpus/manifest.json`, 100 PDFs, every hash verified. `artifacts/extraction-corpus.json` records 100 successful conversions, 916 tables, 835 pictures, 1751 crops, 46123 text elements and 24891 numeric candidates. These are raw extraction counts, not verified result claims.
- Numeric engine calibration/results: `artifacts/planner/{cost-model,results}.json`; latest controlled 40-query totals include planning, 42.3 ms versus 94.3 ms for the best fixed strategy. Separate seed, warm caches, development families, five repetitions. Numerical choices P02=12/P04=28. Planning totals ~1.83 ms.
- Vector, hybrid and reuse reports: `artifacts/{vector-benchmark,hybrid-benchmark,reuse-benchmark}.json`. Hybrid choices P09=16/P10=14 over 30 cases; semantic replay labels are generator truth. All exact comparisons pass.
- Live source predicate checks: `artifacts/semantic-predicates-pilot.json`, SteP=true, Agent-E=true with matching literal source quotes; AgentOccam=unknown. Baselines do not inherit a source paper's architecture. Numerical observations for this experiment use the source-audited fixture.
- Chart comparisons actually ran. DePlot revision is now tracked at `data/benchmarks/deplot-model.json`. Six curated ChartQA validation questions yield Qwen 3/6, Gemma 1/6, DePlot 0/6 with identical downstream reasoning. Scientific crop results remain approximate/unverified. Keep the failures.
- 19 pytest tests pass, including randomized independent numerical references, vector ties/filters, hybrid joins/dedup, caches, normalization/conflicts and live HTTP behavior. Original 14 SQL reference queries/3 guards also pass separately. Ruff passes on new files.
- Local API started with `.venv/bin/evidence serve`, loopback port 8765, tool exec session 98966. It holds RocksDB handles. Stop that specific process before reopening its DBs from another benchmark process if a LOCK error occurs. The real API smoke chose P02 and read 65 rows versus 2500 for the full scan, with matching results across all four paths.
- Git excludes `.env`, caches, generated indexes and large downloaded PDFs. Do not print credentials.

## Immediate next work

1. Add a common planner interface across the existing numerical/vector/hybrid selectors and reuse candidates. The current API enumerates numerical paths; vector/hybrid selectors are still separate experiment implementations. Preserve exact/approximate contracts and include real planning/hydration costs.
2. Refactor the pilot embedding command into resumable corpus-wide text indexing, with bounded batches/cache reuse, stable IDs and cached inference timing provenance. Use real source text for the broader ANN study; simulated embeddings are a separate track.
3. Expand contextual cell/method/result linking across the 100-paper corpus. The bounded wide-table repair now preserves original columns and code selects an overall result column. Unsupported transposed tables/units and structural issues are retained, not silently repaired with reference answers.
4. Freeze final workloads and held-out parameter/template combinations before optimizing against them; the current seed split is a development demonstration, not final evaluation.
5. Finish chart/diagram inventory and source-QA evaluation, then the explorer and report. Keep human review optional and non-blocking.

## Pending interface preference

The Impeccable skill was selected and read. Its context/init flow requires strategic user answers before writing PRODUCT.md. A question is pending asking for compact research workbench vs technical console vs teaching dashboard, and standard accessibility vs specific needs. No answer has arrived at this checkpoint. Do not assume one. Continue backend work meanwhile. If a response arrives, finish the skill setup and build the explorer against the existing live API.

Skill already read: `/Users/anishk/.agents/skills/impeccable/SKILL.md`, `reference/init.md`, `reference/product.md`. `context.mjs` ran once; it reported NO_PRODUCT_MD. Palette seed was hue 60, OKLCH(0.550 0.124 60), with pure white product surfaces recommended. No frontend files or PRODUCT.md were created.

## Known limits worth addressing

- Automatic token/unit checks do not prove row-role accuracy or full PDF recall. The development fixture is Codex-audited, not independent human ground truth.
- Source reporting groups are not verified comparison scopes. Source task/evaluator identities remain unknown where not evidenced.
- The generator now has explicit unit conversions, experiment runs and paired conflicting reports about one result identity, while retaining exactly 50K claims. More realistic distribution/uniqueness/fan-out audits remain useful.
- Rich natural-language proposals can be wrong; literal scope/metric/direction/limit anchors are validated and simple explicit requests use a bounded deterministic parser. Do not claim arbitrary language correctness.
- `scripts/collect_corpus.py` now restores missing pinned PDFs in a fresh checkout even if the tracked manifest already lists 100 papers, and refuses changed source hashes.
- `PredicateTable.attach` restores a frozen predicate manifest into a rebuilt index only after checking configuration content hashes. Semantic policy digests omit incidental replay/latency fields.
- Some cold materialization cases lose until enough repeated lookups amortize their population cost. Do not hide this or claim every plan wins.
