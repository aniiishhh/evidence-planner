# Project cleanup

October 16, 2026. This cleanup reduces stale instructions and disposable work products. It does not retune the planner, remove research failures or change measured results.

## Removed

Five superseded Markdown checkpoints:

- `docs/project-context.md`
- `docs/next-implementation.md`
- `docs/results/dashboard-checkpoint.md`
- `docs/results/natural-language-interface.md`
- `docs/results/corpus-and-extrema.md`

Their useful guidance is consolidated in [the agent handoff](AGENT_HANDOFF.md), current status and reports. Original versions remain recoverable from Git history. No executable/frozen protocol depended on these files.

Also removed `scripts/report_progress.py`, which generated a hard-coded early status from outdated pilot inputs. Current verification and final summaries have documented entry points in [the script guide](../scripts/README.md).

Deleted 292 disposable files (about 10.8 MiB): scratch logs/scripts/renders, duplicate wheel builds, browser snapshots/screenshots, pytest/Ruff caches, project Python bytecode caches and the root Finder metadata file. Deleted the emptied scratch/output directories. Tools can regenerate these work products.

## Relocated and clarified

- Grouped five original design/research/roadmap documents under [design/](design/README.md), with explicit historical-status banners and repaired relative links. The old Voyager catalog snapshot lives there too.
- Reduced the root README to current status, startup, document links and directory roles.
- Added indexes for documentation, results, scripts and data. Frozen experiment scripts stay at their existing paths.
- Moved `tmp/chartqa-source.json` to `data/benchmarks/chartqa/selection-source.json`, preserving its exact bytes and updating its sole script reference. This keeps deterministic ChartQA selection reproducible after deleting `tmp/`.
- Preserved four early version-audit PDFs under local `artifacts/development-history/paper-version-audit/`, and updated the pilot record.

## Preserved

The original proposal, `.env`/placeholder example, installed environment, runtime source/operators, tests, real PDFs, annotation references, active and study indexes, genuine embeddings, model/inference caches, frozen workloads/calibrations/results and failure records remain. Large older data generations are not automatically unused: experiments and provenance still reference them.

The delivery manifest is refreshed for changed paths and documentation. Cleanup checks verify Markdown links, the unchanged ChartQA selection and runtime model compatibility without new inference or benchmark timing runs. The existing 131-test result remains a historical code-delivery check; this cleanup does not present it as a new full-suite run.
