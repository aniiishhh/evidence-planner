# Evidence Planner

A CSE 510 research-evidence engine built around measured plan choices over RocksDB and FAISS. The current implementation includes a working numerical planner, exact/approximate vector paths, hybrid semantic semijoins, versioned summaries/caches, automatic PDF parsing, and bounded extraction experiments.

This is an active implementation. The [roadmap](docs/implementation-roadmap.md) retains the full scope; [implementation status](docs/implementation-status.md) distinguishes working components from remaining evaluation work.

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --all-extras
uv run pytest -q
uv run python scripts/validate_pilot.py
```

The existing `.env` supplies Voyager credentials. Credentials, model-response caches, model files, large PDFs and generated indexes are excluded from Git. The five development PDFs and six bounded ChartQA development images are versioned.

Build or reproduce the numerical planner demonstration:

```sh
uv run python scripts/benchmark_planner.py
uv run evidence build-pilot
uv run evidence query '{"metric_id":"success","reporting_group":"wa-main","k":3}'
uv run evidence explain '{"metric_id":"success","comparison_scope":"mock-1","filters":{"modality":"vision"},"k":10}' --db data/indexes/mock-v1-911
```

Generations are immutable: `build-pilot` intentionally refuses an existing output path. Existing generations can be queried directly; use `--db` with a new path to rebuild. The benchmark resumes existing deterministic generations.

Actual paper text and automatic extraction:

```sh
uv run python scripts/smoke_voyager.py
uv run python scripts/extract_pilot.py
uv run python scripts/evaluate_extraction.py
uv run python scripts/link_pilot_tables.py
uv run python scripts/build_automatic_pilot.py
uv run python scripts/embed_pilot.py
uv run evidence search 'Which agents delegate subtasks to a browser executor?'
uv run evidence ask 'How does Agent-E divide work between planner and executor?' --paper 2407.13032v1
```

The automatic database path is recorded in `artifacts/automatic-pilot.json`; pass that path through `--db` to query its reporting groups. It is separate from the manually transcribed development fixture. Unsupported units, structural issues and uncertain model roles are retained in extraction reports rather than silently repaired using reference answers.

Additional execution/quality experiments:

```sh
uv run python scripts/benchmark_vectors.py
uv run python scripts/benchmark_hybrid.py
uv run python scripts/benchmark_reuse.py
uv run python scripts/label_pilot_predicates.py
uv run python scripts/chart_experiment.py
```

The chart comparison needs the pinned DePlot revision from `artifacts/deplot-revision.json`; it is currently `6e76d62430da16986be3426bae32301fb9115397`. The six ChartQA inputs and references are already pinned in `data/benchmarks/chartqa/manifest.json`. The experiment's initial setup is being consolidated into a single rebuild command; keep these local manifests when replaying this checkpoint.

Expand and parse the pinned 100-paper collection:

```sh
uv run python scripts/collect_corpus.py
uv run python scripts/extract_corpus.py
```

The collector resumes downloads, verifies PDF files, pins versioned URLs and SHA-256 hashes, and records exclusions. It spaces arXiv requests by at least three seconds. The converter processes one paper at a time and resumes complete per-paper runs.

The local live API executes the planner on each request:

```sh
uv run evidence serve
```

Visit `http://127.0.0.1:8765/api/catalog`; send a JSON object with `dataset`, `query`, and optional `all_plans` to `POST /api/run`. The browser explorer is pending interface preferences. No model requests are made by these API endpoints.

## What the measurements mean

- Numerical plans are exact over stored claims under explicit source/comparison policies. A source reporting table never establishes experimental equivalence.
- Exact FAISS results refer to stored float32 cosine vectors. HNSW/IVF require an approximate contract and are evaluated against exact search.
- Synthetic hierarchy: 50,000 observations, 2,500 configurations, shared methods/models, five runs per configuration, four metrics, provenance, unknown metadata and controlled filter/score correlation. Calibration and development evaluation use separate seeds.
- Purposeful workloads demonstrate genuine plan crossovers. They are not a random sample of all research workloads. Final held-out evaluation remains pending.
- Warm local execution, live model latency, cached replay, extraction accuracy and semantic relevance are separate measurements. Read the qualifications in every report.
- Human review is optional and never blocks execution, collection, calibration or demonstrations.

Raw experimental outputs are under `artifacts/`. Durable summaries are under `docs/results/`. No speedup or extracted result is fabricated to make a plan win.
