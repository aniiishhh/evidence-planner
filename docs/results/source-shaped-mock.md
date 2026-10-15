# Source-shaped fictional workloads and genuine description embeddings

October 15, 2026. This completes a source-informed corpus-building checkpoint; final planner/scaling evaluation remains active.

The controlled five-regime workload remains available for deliberate plan crossovers. A separate simulation now bootstraps accepted development-paper shapes: configurations shared across reporting contexts, paper/table fan-out, metric frequencies, raw units and printed precision. The fit uses **1,021 observations from 38 development papers**. The 336 accepted evaluation-paper observations do not fit the generator.

This is a source-informed simulation, not evidence that our extracted subset represents scientific papers generally. Extraction selection affects the observed distributions. Semantic behavior, missing metadata, repeated claims and inconsistent-report rates are declared assumptions. No capabilities or compatible evaluation settings are inferred for real-paper baselines through this process.

## Data and relations

| Property | Seed 510 | Seed 911 |
| --- | ---: | ---: |
| Observations | 50,000 | 50,000 |
| Fictional papers | 1,828 | 1,792 |
| Method configurations | 20,012 | 20,516 |
| Reporting groups | 8,940 | 8,972 |
| Shared synthetic comparison scopes | 198 | 198 |
| Experiment runs / canonical result identities | 48,477 | 48,494 |
| Conflicting result groups | 508 | 512 |
| Missing-modality observations | 4,072 | 3,888 |
| Distinct descriptions / methods | 384 | 384 |

The graph includes papers, methods, models, configurations, benchmarks, reporting groups, evaluation contexts, controlled comparison scopes, runs, evidence, source conflicts and conflict membership. All generated measurements and identities are explicitly fictional. Source IDs survive only as profile/shape provenance. Each claim preserves a raw decimal, unit, conversion factor, normalized value and printed precision.

Each fictional comparison scope has a defined generated task set, evaluator and 30-step protocol. It can span multiple fictional papers, allowing substantive queries over thousands of measurements. This simulated control is distinct from unknown compatibility between the original papers. Capabilities do not have a forced monotone relation to score rank.

Two percent repeated-report and one percent conflicting-report probabilities are declared simulation settings. Repeated reports share result identity; conflicting reports also retain both different values and conflict membership. Unknown planning structure has an explicit third label. Missing modality metadata does not imply that a controller has no input modality.

All requested **1K/10K/25K/50K subsets are nested**. Reloaded files were checked against their base generation by ID, full observation content and checksum. Conflict pairs cannot cross a scale boundary. Entity closure is pruned to retained observations; observations from a configuration can be a stored subset, as explicitly identified by reporting-group coverage. The earlier controlled nested adapter retains its stronger complete-20-claim-block contract.

Independent SQLite references checked 400 numerical/hybrid plan answers per full seed before publication. They cover ranking, COUNT/SUM/MEAN/MIN/MAX, positive/empty filters, both value orders, distinct configurations, both join implementations, and unknown-label exclusion. Empty SUM uses the engine's documented zero identity. These are development execution checks, not a final latency benchmark.

Observed metric/unit/precision frequencies are close to the fitted subset. Seed 510 total-variation distances are about 0.014, 0.014 and 0.016 respectively; the full machine-readable summary includes both seeds. This check establishes implementation behavior, not external statistical realism.

## Embeddings and retained failure

Both configuration indexes use real Voyager `qwen3-embedding-4b` outputs at 2,560 dimensions. Exact-content deduplication embeds only **384 distinct descriptions**, then assigns that exact vector to every matching configuration while preserving its ID, paper and method relation. No random or perturbed vectors stand in for genuine model output. Inputs are sorted so the second seed replays all 16 cached provider batches rather than issuing duplicate inference.

FAISS Flat, HNSW and IVFFlat indexes are built over configuration identities, with RocksDB metadata/postings. Expanded identical vectors create storage/work and deterministic tie-resolution costs; they do not create independent semantic examples. Each full vector directory occupies roughly 0.8 GB because it contains the matrix plus three index representations. A deduplicated physical vector representation is a possible future comparison, not the representation measured here.

Ten explicitly labeled development questions per seed query the actual embedding service, rather than reusing corpus vectors as queries. Exact subset/global alternatives agree. Nine questions retrieve five configurations matching their generator label; one question about unspecified planning structure instead retrieves an explicitly non-hierarchical description. All five results often share one description, so this is nine successful query probes out of ten, not 45 independent relevance annotations. The failure remains recorded; no language or embedding tuning used it as held-out evidence.

These probes do not certify arbitrary semantic understanding. Hybrid execution uses the separate frozen true/false/unknown policy; similarity alone cannot prove that a method satisfies a capability condition.

## Reproduction

```sh
uv run python scripts/build_realistic.py
uv run python scripts/embed_mock.py --seed 510 --diagnostic
uv run python scripts/embed_mock.py --seed 911 --diagnostic
```

Published local descriptors are `artifacts/realistic-mock-<seed>.json` and `artifacts/semantic-mock-<seed>.json`. The durable compact record is [source-shaped-mock.json](source-shaped-mock.json); raw datasets, indexes, API caches and exhaustive per-group audits remain ignored generated artifacts. The live dashboard continues to use the real-paper text index while these mock indexes await final planner/workload integration.

Validation: 54 repository tests pass, including split exclusion, deterministic generation, source-profile hashes, nested preservation, conflict/run/comparison references, raw-unit contracts and exact input deduplication with distinct IDs and metadata filtering. Final held-out templates, source QA, chart/diagram evaluation and planner resource/regret studies remain unfinished.
