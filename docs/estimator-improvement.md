# Focused estimator improvement

1. Audit prediction/measurement boundaries and replay saved QA database operations; preserve frozen answers and references.
2. Freeze a workload with grouped training/tuning/test partitions and a separately labeled curated route demonstration. Cover numerical, semantic and hybrid access with real data and existing mocks where useful.
3. Measure eligible alternatives in randomized order, check result agreement, compare existing estimates, corrected regression and a small tree model. Select using tuning data only.
4. Activate a compatible model only after held-out validation. Report prediction errors, fastest/near-fastest choices, route counts, planning overhead and limitations for the full replay and curated demonstration separately.
5. Run the unchanged passage-only DeepSeek RAG baseline on the frozen QA questions if supported. Preserve results separately; do not mix historical and fresh scores.

Use bounded measurements and focused tests; no ingestion rerun, answer-driven tuning, routing overrides or edits to frozen evaluation artifacts. Save a compact JSON report and a readable text report. Commit changes.

Status: audit in progress.
