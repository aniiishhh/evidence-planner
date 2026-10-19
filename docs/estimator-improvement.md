# Focused estimator improvement

Latest update (October 19): [current replay and calibration](results/estimator-choice-v2.md). All captured QA dispatches and separate coverage probes were timed; route-changing candidates did not generalize reliably. The final shared-context calibration improves predicted milliseconds while preserving prior route ordering. The checkpoint below documents the earlier implementation.

1. Audit prediction/measurement boundaries and replay saved QA database operations; preserve frozen answers and references.
2. Freeze a workload with grouped training/tuning/test partitions and a separately labeled curated route demonstration. Cover numerical, semantic and hybrid access with real data and existing mocks where useful.
3. Measure eligible alternatives in randomized order, check result agreement, compare existing estimates, corrected regression and a small tree model. Select using tuning data only.
4. Activate a compatible model only after held-out validation. Report prediction errors, fastest/near-fastest choices, route counts, planning overhead and limitations for the full replay and curated demonstration separately.
5. Run the unchanged passage-only DeepSeek RAG baseline on the frozen QA questions if supported. Preserve results separately; do not mix historical and fresh scores.

Use bounded measurements and focused tests; no ingestion rerun, answer-driven tuning, routing overrides or edits to frozen evaluation artifacts. Save a compact JSON report and a readable text report. Commit changes.

Status: complete. Detailed text results: `results/estimator-refresh-v1.txt`.

- Recovered all 397 saved execution steps from 247/257 QA questions; ten questions had no executable program.
- Measured 631 operations; 15 deliberately constructed operations were refused for incomplete source extraction. Successful alternatives preserve the same results.
- Extra Trees won the tuning comparison. Warm held-out error: 1.09x median; 53/57 exact fastest choices.
- A post-idle audit exposed a 6.94x error. Added train-only route calibration for gaps between operations; remaining held-out error is 1.17x median, 35/37 within 2x, 34/37 exact fastest.
- Curated physical demonstration: six routes, five examples each. It uses precompiled queries/document vectors and is labeled separately from natural-language QA.
- Production uses the state-aware fitted model. Frozen QA answers/references and ingestion are unchanged.
- Text-only RAG assessment completed on all 257 questions: 173/257 strict successes versus 218/257 preserved engine successes. Two baseline run failures are retained. Text RAG is stronger on method/caption explanation; the structured engine's advantage is numerical evidence.
