Current revamp checkpoint: see [implementation status](../docs/implementation-status.md). `evidence serve` loads the published 100-paper descriptor; the original 15-paper pilot is preserved. `ingest_bar_relations.py` and `publish_bar_relations.py --embed --activate` are the frozen native-bar stage/publication commands; they preserve previous generations. `build_revamp_mocks.py` publishes separate fictional scales; `check_revamp_mocks.py` uses independent SQLite truth. Use fresh output paths for changed QA implementations. Do not run historical benchmarks or refit costs merely to repeat existing measurements.

# Script entry points

Run from the repository root with `.venv/bin/python scripts/<name>.py` or `uv run python scripts/<name>.py`. The active dashboard is `uv run evidence serve`; historical ANN startup uses `uv run evidence serve --legacy --warm-ann`.

A script not imported by the server can still be necessary for reproducibility. Frozen experiment entry points stay at their existing paths. Do not run every script to “refresh” the project; most ingestion/inference/evaluation work is already complete.

`verify_revamp_rebuild.py` is the active pilot’s offline physical rebuild checker (saved output is protected against accidental overwrite); it uses the current order-preserving builder, not the historical one.

`final_cost_pass.py` is the completed bounded native calibration pass; `evaluate_revamp_pilot.py` is the current 26-question development runner. Their saved outputs are in `artifacts/revamp/`; ordinary reading does not require rerunning them. Most commands below refer to historical experiments.

## Ordinary verification and saved-result summaries

| Entry point | Purpose |
| --- | --- |
| `improve_estimator_v2.py`, `audit_estimator_choice_v2.py`, `report_estimator_choice_v2.py` | Offline replay of captured current QA operations, context calibration, fresh forward timing audit, compatible activation, and [report](../docs/results/estimator-choice-v2.md). No inference. Existing measurements and prior model are local binding-sensitive artifacts; preserve completed runs. |
| `evaluate_improvements_v2.py`, `rerun_text_baseline_v3.py`, `audit_improvements_v2.py`, `report_improvements_v2.py` | Latest frozen paired QA and citation-constrained passage-only baseline, intent-curated NL showcase, physical audit, and [report](../docs/results/accuracy-routing-v2.md). Read saved results by default; fresh runs require versioned outputs and can incur inference costs. |
| `run_overall_qa.py` → `audit_overall_estimator.py` → `report_overall_results.py` | Versioned 257-question refresh, offline 24-operation route audit, then aggregation with the final 26 chart results into [overall results](../docs/overall-results.md). Read saved results by default; the first command makes paid inference calls. |
| `validate_revamp_design.py` | Check isolated M2 schemas, source-bound examples, 26 development drafts and input/scoring separation; no ingestion or runtime publication. Explicit `--write-schemas`/`--write-manifest` freeze intentional design snapshots. |
| `audit_revamp_dependencies.py` | Rebuild M2a static import/caller, descriptor/UI and frozen-cost binding inventory; no runtime module imports, inference or deletion. |
| `verify_delivery.py` | Check saved-input hashes and runtime model compatibility; no inference. `--write-manifest` deliberately refreshes the local delivery inventory after changes. |
| `verify_source_references.py`, `verify_source_answers.py` | Check source-bound annotation files and arithmetic, not new accuracy predictions |
| `verify_rebuild.py` | Fresh isolated physical rebuild from saved canonical data/embeddings; no inference |
| `summarize_source_qa.py`, `summarize_scientific_charts.py` | Read saved final predictions and publish source reviews |
| `summarize_evaluation.py`, `audit_routes.py` | Summarize the numerical/hybrid study and route distributions |
| `validate_pilot.py`, `audit_datasets.py`, `verify_automatic_hybrid.py` | Reference/record/execution checks; distinct from independent source accuracy |

## Corpus and source pipeline

- Revamp M1: `inventory_revamp_pilot.py` rebuilds the frozen 15-paper inventory and linked panel views from existing source files; no inference, embeddings or active database publication. See [the cohort report](../docs/revamp-pilot-cohort.md).
- Collect/convert/embed: `collect_corpus.py`, `extract_corpus.py`, `embed_corpus.py`.
- Source-shaped mock build/embeddings: `build_realistic.py`, `embed_mock.py`.
- Source linking: `link_corpus.py`, `link_configuration_text.py`.
- Difficult-table recovery: `ground_source_tables.py`, `interpret_grounded_tables.py`, `recover_geometric_tables.py`, `validate_grounded_layouts.py`, `publish_geometric_tables.py`.
- Figure/source-QA inventory and freeze: `inventory_figures.py`, `source_qa_inventory.py`, `freeze_source_qa.py`.

These can download, perform actual Voyager inference or publish new data. Preserve versions, caches and rejection ledgers. Review arguments and the relevant report before running them.

## Frozen physical experiments

| Family | Entry points |
| --- | --- |
| Numerical/hybrid | `freeze_workloads.py`, `evaluate_planner.py`, `evaluate_reopened.py`, `evaluate_adaptive.py` |
| Vectors | `freeze_vector_workloads.py`, `evaluate_vectors.py` |
| Numerical reuse | `freeze_reuse_workloads.py`, `evaluate_reuse.py` |
| Analytical extension | `evaluate_analytical.py` |
| Source composition | `calibrate_source_tables.py` (development calibration only) |
| Plots | `plot_evaluation.py`, `plot_vectors.py`, `plot_reuse.py` |

Exact reproduction commands/settings are in [the result reports](../docs/results/README.md). Completed checkpoints resume only with matching bindings. Changed code/data/models require preserved/versioned experiments, not overwriting the original evidence.

## Source answering and chart experiments

- Final: `evaluate_source_qa.py`, `evaluate_scientific_charts.py`.
- Development: `source_qa_development.py`, `scientific_chart_experiment.py`.
- ChartQA auxiliary: `chart_experiment.py`; its original selection input now lives at `data/benchmarks/chartqa/selection-source.json`, outside disposable `tmp/`.

Final question sets have already been inspected. They are useful regression cases, not untouched new confirmation data after tuning. Final source-QA replay needs the local server catalog. Keep chart/PyTorch work in its isolated runner to avoid importing FAISS's runtime into that process.

## Earlier pilot/development utilities

`build_pilot_fixture.py`, `build_automatic_pilot.py`, `extract_pilot.py`, `embed_pilot.py`, `link_pilot_tables.py`, `label_pilot_predicates.py`, `evaluate_extraction.py`, `benchmark_planner.py`, `benchmark_hybrid.py`, `benchmark_vectors.py`, `benchmark_reuse.py`, and `smoke_voyager.py` preserve development/rebuild capabilities. Their original results are not current source-quality evidence. The obsolete `report_progress.py` was removed because it regenerated a hard-coded early status from outdated pilot inputs.

Do not delete ignored data or older generation directories based on filename age alone. Models, frozen workloads, failure records and source provenance can still depend on them.


### Mixed evidence repairs

- `build_evidence_units.py`: build a new immutable table/figure generation with every column preserved. Historical index directories remain intact.
- `calibrate_mixed_retrieval.py`: fit P05/P06/exhaustive-P08 costs separately on the active text/unit indexes and validate disjoint source-vector probes. No model calls; existing calibration files are immutable.
- `evaluate_mixed_answering.py --dataset source-qa-generic-v3 --split all --output-prefix NAME`: run the declared generic **development regression** with strict full-answer model-assisted grading. Input/code/index/calibration/model hashes bind resume. New versions never overwrite historical predictions.
- Add repeatable `--question-id ID` options for a targeted repair check. Selected IDs are bound in the output; a subset result must not be presented as a full-run score.
- Add `--rescore artifacts/source-qa-v2-mixed/predictions_all.json --dataset source-qa-v2` to grade saved v2 outputs without regenerating answers. Use a distinct output prefix. Reference corrections are applied as a hash-bound overlay, leaving frozen originals unchanged.
