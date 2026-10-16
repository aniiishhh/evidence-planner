# Run, verify and rebuild

Use Python3.12 from the locked environment. From the repository root:

```sh
uv sync --locked --all-extras
uv run evidence serve --warm-ann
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
