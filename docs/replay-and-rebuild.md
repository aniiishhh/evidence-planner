# Run and restore the active pilot

Use Python 3.12 and the locked environment:

```sh
uv sync --locked --all-extras
uv run evidence serve
```

Open [the dashboard](http://127.0.0.1:8765/), or run `uv run evidence ask "How does ShowUI select useful visual tokens from a screenshot?"`. Add `--json` for the full trace. Both entry points use `revamp/grounded_runtime.py`, not the legacy query dispatcher. The active descriptor is `data/revamp/composite-units-v2/searchable.json`; startup verifies its generation and source bindings. Compatible local cost models activate by implementation/data identity.

For a separate fictional dataset:

```sh
uv run evidence serve --port 8766 --descriptor data/revamp/mock-attributes-5101/50000/searchable.json
```

Fresh text interpretation/synthesis uses the configured OpenRouter DeepSeek provider. Query/document embeddings use Voyager. Credentials remain in private `.env`; `.env.example` supplies names only. Exact cache hits can replay inference, so repeated queries do not establish fresh-provider latency.

## Local inputs and saved verification

A code-only checkout cannot start the populated pilot. Preserve the published descriptor and its referenced generation directory, `artifacts/revamp/active.json`, native index/cost artifacts, original PDFs, source packs/crops, `data/revamp/`, and genuine embedding arrays/caches. These large artifacts are Git-ignored. `src/evidence_planner/revamp/publication.py:verify_generation` checks source and generation bindings when opening a generation. Do not edit frozen ingestion/publication files to bypass a failed binding; restore them or publish a new version.

Saved QA: `artifacts/revamp/qa-v1/final-pilot-predictions.json` (26-question complete development run), plus `scope-followup-v1.json`, `intent-followup-v1.json`, `source-predicates-followup-v1.json` and `source-predicate-domain-v1.json` (separate targeted repairs, including preserved failures). Saved bounded cost report: `artifacts/revamp/final-costs-v1/report.json`. Read these without contacting providers. The full QA runner is `scripts/evaluate_revamp_pilot.py`; do not rerun it merely to read results. `scripts/final_cost_pass.py` resumes its compatible saved samples, but a newly changed implementation requires a distinct experiment; do not refit on validation outputs.

The current generation also passed a fresh offline physical rebuild: 35,139 records, 873 native columns and 3,256 genuine vectors, including Decimal covering-order references and three exact neighbor comparisons. See [the current rebuild result](results/revamp-rebuild-v1.json). Command: `uv run python scripts/verify_revamp_rebuild.py`; an existing report is protected against accidental reruns/overwrite. The builder uses `ordered_store.EvidenceStore`, matching current publication; the old store builder preserves historical tie encoding. This rebuild took 14.7 seconds and made no network calls. Complete from-PDF reconstruction still depends on local pinned inputs/caches and external model availability. See the milestone plan for staged publishers; never run every historical publisher in sequence against active data.

---

The following retained instructions reproduce the **historical engine and its frozen studies only**. They do not validate the current pilot or its accuracy.

# Historical engine replay and rebuild

Use Python3.12 from the locked environment. From the repository root:

```sh
uv sync --locked --all-extras
uv run evidence serve --legacy --warm-ann
```

Open http://127.0.0.1:8765/. The current workspace already has the corpus, calibrated artifacts, genuine embeddings and indexes. Fresh language/embedding calls need the private `.env` configured from `.env.example`. Never commit that file or put credentials in browser code. Repeated identical inference requests can reuse the credential-free content cache; the interface distinguishes replay and original-call time.

## Saved-result replay without fresh inference

```sh
uv run python scripts/verify_source_references.py
uv run python scripts/verify_source_answers.py
uv run python scripts/verify_delivery.py
uv run python scripts/summarize_source_qa.py
uv run python scripts/summarize_scientific_charts.py
```

The summaries read saved predictions and separate scoring files; they never call Voyager. The final prediction runners resume complete compatible reports without making more requests:

```sh
uv run python scripts/evaluate_source_qa.py --split evaluation
uv run python scripts/evaluate_scientific_charts.py
```

The source-QA runner needs the local server's catalog, even when resuming. Changing a frozen code/model/input binding refuses reuse. Preserve/version a new experiment; do not overwrite the published result or call a reused evaluation set untouched.

## Tested fresh physical rebuild

```sh
uv run python scripts/verify_rebuild.py
```

This rebuilds actual automatic and 50K mock RocksDB indexes plus the full 18,153×2,560 Flat vector index and RocksDB vector metadata in fresh temporary directories. It checks 24 native plan answers against a direct independent reference, source-table composition against known printed values, and three exact neighbor queries against the original vector generation. It makes no network calls, cleans up temporary indexes, and leaves the running server's writable index alone. The completed [rebuild result](results/isolated-rebuild-v1.json) is evidence of this fresh build, not merely an existing-index open.

Saved canonical JSON and real embedding matrices are prerequisites. This test is **not** a fresh100-PDF download, a repeat of model-based extraction, ANN retraining or the complete performance studies. Normalization can change float32 byte patterns, so rebuilt vector neighbors are checked while original ANN quality/calibration cannot be transferred to a newly trained graph automatically.

## From a code-only checkout

Large inputs and raw artifacts are intentionally ignored by Git. A clean checkout therefore cannot launch the fully populated dashboard until data are restored or reconstructed. Preserve `data/generated/`, `data/extracted/`, `data/indexes/`, source PDFs, `artifacts/`, and optionally the credential-free `data/cache/` in a separate local backup. The delivery manifest identifies the runtime and evaluation inputs by hash; it does not bundle the private `.env`.

Pinned collection/conversion/embedding entry points are `collect_corpus.py`, `extract_corpus.py`, `embed_corpus.py`, `link_corpus.py`, the geometric recovery/publication scripts, and `build_realistic.py`. They resume compatible stages. Live Voyager calls and downloads are needed where caches/inputs are absent; model availability and arXiv access are external dependencies. Do not substitute random vectors, fabricated paper results or new model outputs for a pinned result.

Each historical study has its exact freeze/calibration/evaluation commands in its result report. Full reproduction of those studies can be expensive and is optional for ordinary use. Existing measured results remain authoritative; a convenience verification does not rerun or replace their timings.
