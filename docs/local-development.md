# Local testing and calibration

Work on a feature branch. Keep `.env`, restored databases, provider caches, and
new measurement artifacts out of Git. The existing frozen studies remain
historical results; do not overwrite them when running changed code.

## Restore and check providers

Restore the published generations and their referenced source files from the
runtime archive, retaining repository-relative paths. Table/chart crops must
resolve inside `data/extracted/`, and PDFs inside `data/`: an external symlink
can fail the application's source-path checks. Keep one physical copy of the
large source files and databases. Do not copy another machine's `.venv` or `.env`.

Use your own `VOYAGER_API_KEY` and `OPENROUTER_API_KEY` in `.env`, with
`VOYAGER_BASE_URL` from `.env.example`. Query embeddings must pass the stored
model/endpoint/dimension contract and compatibility-anchor check. A successful
authentication check alone does not establish embedding compatibility.

## Measure a local estimator

The saved demo model is tied to Python/library versions, FAISS thread count,
source generation, indexes, and implementation. Do not change its identity to
make a different environment appear calibrated.

```sh
uv sync --locked --extra estimator
uv run --extra estimator python scripts/calibrate_local_estimator.py \
  --output-dir artifacts/local-estimator-NEW-RUN \
  --max-cases 120 --repetitions 3 --activate --serve --port 8765
```

This command checks the generation, selects captured typed programs and saved
query vectors before measuring, and measures eligible primary routes in a
deterministic shuffled order. It uses warm and one-second-gap samples, preserves
source-group splits, fits on train, chooses among three fixed model families on
tune, and reports test results separately. It makes no inference calls and does
not use expected QA answers to train the estimator.

Activation requires better held-out median prediction error than the old-machine
reference and no material total-runtime regression versus unfitted routing.
Inspect p95 prediction error too: passing the activation gate does not establish
improved tails. These are local resident-index measurements on development
programs, not blind generalization or end-to-end answer speedups. A refused
operation is recorded instead of silently removed or retried for a better time.
For repeated development runs on an unchanged generation already fully verified
locally, `--reuse-verified-generation` rechecks its pinned manifest/ready hashes
and avoids repeating the expensive full record/index audit. The protocol records
that choice; it is not a substitute for checking a newly restored generation.

The command uses four FAISS threads. To reopen the resulting model later:

```sh
OMP_NUM_THREADS=4 uv run --extra estimator evidence serve --port 8765
```

Normal execution selects only primary routes. Scan references remain available
when explicitly requested through **Measure equivalent routes** and **Include
scan reference paths**. An untrained reference route must never win merely
because its fitted coefficients are zero.

## Mock correctness and scale probes

```sh
uv run --extra estimator python scripts/benchmark_local_mocks.py \
  --output-dir artifacts/local-mocks-NEW-RUN --repetitions 5
```

This measures the restored 1K, 10K, 25K and 50K measurement-candidate generations.
MAX, exact mean, and missing count are checked against separate generator truth
queried through SQLite. Semantic and linked-measurement routes must return
equivalent exact outputs. Their query vectors come from stored documents: these
are physical access-path probes, not natural-language retrieval quality tests.

The output contains an excluded warmup, repeated p50/p95 timings, vector work,
application record-read counters, and primary/reference alternatives. A few
repetitions provide diagnostic timing distributions, not stable production tail
latencies. Run scale measurements separately from other CPU-heavy work.

## Live application checks

With the server running, save the default eight diagnostic cases using:

```sh
uv run --extra estimator python scripts/smoke_live_app.py \
  --output-dir artifacts/local-smoke-NEW-RUN
```

Use calculation, grouping, text explanation, chart comparison, linked values,
and deliberately unsupported whole-corpus aggregate questions. For each, save
the compiled source/population, retrieved evidence, selected and eligible routes,
equivalent-output comparisons, answer status, limitations, and stage timings.

Distinguish execution success from answer support. A partial answer keeps its
supported statements and limitations. Rejected wording retains source results
without presenting the request as a successful answer. The UI reports selected
measurement sampling and cached answer wording when those fields are available.

Cached provider responses can make repeats much faster. Do not interpret those
times as fresh model latency, or infer a whole-request speedup from local
database improvements. Source images, table/figure identifiers, and numerical
values each need their own support; an identifier is not permission to invent
a measured value with the same number.
