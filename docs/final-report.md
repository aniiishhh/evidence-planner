# Final report

Updated November 6, 2026. Evidence Planner is a research-paper evidence system with a **100-paper corpus**, source-linked records in RocksDB, semantic retrieval through FAISS, and a cost-based planner. The current evaluation is the frozen 80-question demonstration: 30 numerical, 25 chart, and 25 semantic questions.

## Measured results

The v2 grounded engine produced **71/80 complete answers (88.8%)**: 25/30 numerical, 23/25 chart, and 23/25 semantic. It also produced three partial, three wrong, and three unanswered results. The passage-only text RAG baseline produced 37/80 complete answers; its answers and judgments were reused from the validated v1 evaluation, and its latency and cost are historical measurements.

The source-grounded automatic judge is not a set of human gold labels. This selected demonstration does not establish performance on arbitrary papers or questions. See the [complete v2 report](results/final-demo-v2.md) for chart modes, numerical subcategories, costs, latency, and the route replay.

## System contribution

The system separates document preparation from question answering. It stores evidence with source links, uses database operators for supported numerical filters and arithmetic, and retrieves passages or figure context for semantic and visual questions. Its six primary planner routes are N_POST, N_ORDER, P05, P06, P05_POST, and P06_POST.

In the v2 offline replay, all 101 captured answer operations had equivalent outputs across eligible routes. Cost-based selection chose the measured fastest route on 93 operations and was within 20% on 97. This is a local operator replay, not an end-to-end speedup claim; millisecond predictions remain poorly calibrated.

## Limitations

The 90% complete-answer aspiration was not reached. Linked-measurement questions and some broad semantic requests still miss required evidence. Cross-paper numerical pooling is deferred. The 50K mock data supports known-answer database and scale checks only; its fictional measurements are not research findings.

For the frozen scope, category details, and artifact links, see the [v2 results report](results/final-demo-v2.md), the [delivery plan](final-delivery-plan.md), and the [project overview](../README.md). Earlier scientific studies and their saved artifacts remain preserved as historical development evidence.
