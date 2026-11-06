# Implementation status

Updated November 6, 2026. The active system contains a curated collection of **100 research papers** and a natural-language query engine over RocksDB evidence and FAISS search. The current answer-quality result is the frozen **80-question** demonstration: 30 numerical, 25 chart, and 25 semantic questions.

## Current results

The v2 grounded engine produced **71/80 complete answers (88.8%)**: 25/30 numerical, 23/25 chart, and 23/25 semantic. Three answers were partial, three were wrong, and three were unanswered. The passage-only text RAG comparison scored 37/80; those answers and judgments were validated in the v1 run and reused, so its timing and cost are historical. The automatic source-grounded judge is not human gold, and this curated set does not establish blind generalization.

The offline physical replay found equivalent outputs for all **101** captured answer operations. The selected route was the fastest eligible route on **93/101** operations and within 20% of fastest on **97/101**. This measures local route choice, not end-to-end speed. Estimated milliseconds remain poorly calibrated.

## Current system

PDFs are parsed before questions are asked. Source-linked passages, table values, and figure/chart metadata are stored in RocksDB; FAISS indexes searchable text representations. At query time, the system finds candidate evidence, compiles a typed request, chooses among eligible physical plans, executes database operations, and returns sourced answers. The six primary routes are N_POST, N_ORDER, P05, P06, P05_POST, and P06_POST. The planner selects by estimated cost; it does not rotate routes to create artificial variety.

The separate **50K mock dataset** contains fictional measurements for scale and operator checks. It is synthetic database evidence, not a second natural-language question set or scientific result.

## Remaining limits

- The 90% complete-answer aspiration was not met. Linked-measurement requests remain difficult: 4/8 were complete.
- Broad semantic discovery can cite separate papers, but cross-paper numerical pooling is deferred.
- The text comparison is passage-only; it does not read chart images or calculate from structured table cells.
- The chart workload is curated, and automatic grading can make mistakes.
- Route-ranking success does not imply accurate time prediction or a faster whole request.

See the [v2 results report](results/final-demo-v2.md) for the category breakdown and qualifications, and the [delivery plan](final-delivery-plan.md) for the frozen workload decisions.
