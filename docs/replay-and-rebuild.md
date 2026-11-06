# Run and restore the project

The active corpus contains 100 real papers. The focused evaluation set contains 80 questions, split into 30 numerical, 25 chart and 25 semantic questions. Current measurements are in the [v2 results report](results/final-demo-v2.md).

## Start the dashboard

Use Python 3.12 and the locked environment. Restore the local data and trained model artifacts before starting the populated demo.

```sh
uv sync --locked
uv run python scripts/bind_final_demo_costs.py --serve --port 8765
```

Open [the dashboard](http://127.0.0.1:8765/). The command verifies the physical cost contract and loads the compatible measured model. The active real-paper descriptor is `data/revamp/corpus-v1/searchable.json`, also selected by `artifacts/revamp/active.json`.

The regular CLI uses the same query engine.

```sh
uv run evidence ask "What is the total cost across the four construction stages listed in AutoWebWorld's stage-cost breakdown?" --descriptor data/revamp/corpus-v1/searchable.json
```

Add `--json` to inspect the complete response. Private credentials belong in `.env`. The names are documented in `.env.example`. Query-time DeepSeek uses OpenRouter and inference.net. Embeddings use Voyager. Identical model requests can replay cached responses, so repeated questions do not establish fresh-provider inference speed.

## Inspect saved results

The [focused answer report](results/final-demo-v2.md), [per-question results](results/final-demo-v2.json) and [route replay summary](results/final-demo-routes-v2.json) can be read without inference calls.

Raw v2 answers, judgments and query vectors are stored under `artifacts/revamp/final-demo-v1/evaluation-v2/`. The validated text-only baseline is reused from `evaluation-v1/`. The directory's `final-demo-v1` component names the frozen question collection.

```sh
uv run python scripts/evaluate_final_demo.py report --version v2
uv run python scripts/report_final_demo.py --version v2
```

These commands aggregate existing local outputs. Running the evaluator's `run` phase generates new inference calls. An implementation change requires a new versioned run with preserved input bindings.

## Open the separate mock dataset

```sh
uv run evidence serve --port 8766 --descriptor data/revamp/mock-attributes-5101/50000/searchable.json
```

The mock generation contains fictional measurements and known-answer operator checks. It is separate from the real-paper question set.

## Restore or rebuild data

A code-only checkout does not contain the populated databases. Preserve the published descriptor and generation directory, original PDFs, source packs and crops, RocksDB/FAISS files, genuine embedding arrays, native indexes and measured model artifacts. These large files are Git-ignored. Credentials stay separate from backups shared with others.

`verify_generation` in `src/evidence_planner/revamp/publication.py` validates publication bindings. Restore missing pinned inputs or publish a new generation when they differ. The staged corpus driver is `scripts/ingest_corpus.py`, with `prepare`, `ingest` and `publish` phases. Rebuilding extraction requires its optional dependencies and model access when cached inputs are unavailable.

Earlier experiment files retain their original hashes and paths. Their commands and scores describe those experiments. Use the current descriptor and focused results above for this presentation.
