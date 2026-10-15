# Resume from this checkpoint

October 15, 2026. Continue the active full-project goal. Do not mark it complete after the dashboard milestone.

## Completed foundations

- Git main has milestone commits; no remote/push. Latest backend milestone: `a57482e`. Check `git log` for the subsequent dashboard commit.
- Python 3.12.13, `.venv/bin/python` or `uv run`. Credentials in `.env`; never print them.
- Current numeric schema: engine-v2. Generations: `pilot-v2`, `mock-v2-510`, `mock-v2-911`, `mock-reuse-v2-911`; automatic path in `artifacts/automatic-pilot.json`. Preserve old generations.
- `UnifiedPlanner` in `engine.py` now dispatches numerical, semantic and hybrid execution and versioned reuse candidates. API and CLI use it. P01–P12 registry; exact/approximate validity enforced.
- Corpus embedding is **finished**. Do not repeat it: `artifacts/semantic-corpus.json`, 18,153 chunks, all 100 papers, `qwen3-embedding-4b`, dimension 2560. Core index SHA `2ec50d7a9cf15d06492d29e940c20e83e9351f833c0bbdd92f03c929f5e86761`. Stage: 757 batches, 40 cache replays, 717 fresh requests, two workers, ~778 seconds.
- Resumable corpus embedding is implemented in `text_indexing.py` / `scripts/embed_corpus.py`. Each vector generation has actual RocksDB metadata postings/coverings/full text records, opened read-only after publication.
- P08 exhaustive unquantized IVF is exact under checked conditions; HNSW and partial IVF remain approximate. `scripts/benchmark_vectors.py --corpus` completed 64 cases; P05/P06 and exact IVF IDs agree. Current ANN fitting uses development results, not final held-out evidence.
- All 100 PDFs converted; raw counts and known quality limitations are in `implementation-status.md`. Only 32 automatic structured numerical claims currently accepted. Do not conflate corpus text indexing with complete structured result extraction.
- User chose **Visual teaching dashboard; standard accessibility; no visual reference**. This is answered and implemented. Do not ask again. `PRODUCT.md` records direction.
- The latest user preference is **natural language first**, three visible example questions, categories and a more-examples list. Implemented; technical controls are under collapsed Advanced query controls. `/api/interpret` and `natural.py` validate typed numerical/semantic/hybrid requests or return a short clarification. Interpretation/model inference timing is separate from execution. Do not restore a dropdown-heavy default.
- Web files in `src/evidence_planner/web/` now implement all three live query types, estimates/observations/work, rank histograms, source evidence, diagnostics and explicit approximation failures.
- `POST /api/embed` calls Voyager server-side; `/api/run` accepts numerical, semantic (prepared vector + model), and hybrid requests. `/api/catalog` exposes registry, generations, policy counts and raw extraction summaries. Same-origin loopback checks and body-size limits remain.
- 31 pytest tests pass, including offline embedding endpoint failure/sanitization. Live browser queries, source-crop decoding, aggregate/empty/error states, mobile width, keyboard tabs and reduced motion were checked. Wheel contains web assets. Screenshots are ignored under `output/playwright/`.

## Processes

The local server runs `.venv/bin/evidence serve --warm-ann` on port 8765. Identify it with `lsof -nP -iTCP:8765 -sTCP:LISTEN` and verify its command before stopping/restarting. It holds numeric writable RocksDB handles. Stop it before a different process opens those numeric generations. Vector metadata handles are read-only. No corpus embedding process remains.

## Next implementation work

1. Expand contextual structured linking beyond the five-paper pilot. Inspect existing `link_pilot_tables.py` / `build_automatic_pilot.py`, make corpus stages resumable, preserve raw tables/crops, enforce unit/method/header/benchmark checks and retain rejects. No reference-answer substitution.
2. Add a corpus-wide chart/diagram inventory with explicit supported/unsupported types and extraction quality; retain the six-question ChartQA/DePlot failures. Diagram evidence should support architecture claims with source provenance rather than invent numeric measurements.
3. Freeze final template/parameter/query-vector splits **before** calibrating final models. Keep existing development demonstrations separate. Exact correctness references, cost regret, planning/hydration, cold/warm loads, live embedding and frozen semantic replay all need distinct accounting. Current ANN fits use development results; split calibration/holdout in the final experiment.
4. Broaden source-QA/relevance evaluation and schema/distribution audits; human review is optional.
5. Consolidate a clean rebuild/evaluation entry point and final report. The goal retains full M0–M9 scope.

## Source caveats to preserve

SteP 804 versus WebArena 812 populations, Agent-E WebVoyager versus WebArena, 73.1/73.2 conflicting claims and `.33` ratio → 33 percent (not substituted 33.5). Source reporting groups do not certify experiment equivalence. Similarity, exact execution and extraction truth are separate.

Skill state: Impeccable context/init/product files were read, context script ran once and palette seed was hue 60. Do not repeat init. Playwright CLI skill was read and used for actual browser verification. No subagents were requested or used.
