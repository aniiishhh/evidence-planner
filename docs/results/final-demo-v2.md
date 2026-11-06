# Final demo results

Evaluation manifest: `109e4bcf97562c36bc4bb9d7d4f679a31039ae3f3c2db8a90f5b7a66ce38610a`.

## Answers, latency, and known cost

Grade columns are complete / partial / wrong / unanswered / other.
Cost is the sum of provider-reported tracked answer-chat costs; coverage counts tracked chat calls with a reported cost.
Latency is end-to-end per-question time under concurrent inference and is descriptive.

| Slice | System | Questions | Grades C/P/W/U/other | Median seconds (timing source) | Known answer cost | Cost coverage |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Overall | Grounded engine | 80 | 71/3/3/3/0 | 7.46 (fresh) | $0.1722 | 291/291 calls (100%) |
| Overall | Text RAG | 80 | 37/5/5/33/0 | 2.00 (reused from evaluation-v1) | $0.0581 | 80/80 calls (100%) |
| Numerical | Grounded engine | 30 | 25/1/2/2/0 | 5.15 (fresh) | $0.0878 | 100/100 calls (100%) |
| Numerical | Text RAG | 30 | 6/3/2/19/0 | 1.95 (reused from evaluation-v1) | $0.0220 | 30/30 calls (100%) |
| Chart | Grounded engine | 25 | 23/0/1/1/0 | 8.96 (fresh) | $0.0375 | 96/96 calls (100%) |
| Chart | Text RAG | 25 | 6/2/3/14/0 | 1.67 (reused from evaluation-v1) | $0.0165 | 25/25 calls (100%) |
| Semantic | Grounded engine | 25 | 23/2/0/0/0 | 8.43 (fresh) | $0.0469 | 95/95 calls (100%) |
| Semantic | Text RAG | 25 | 25/0/0/0/0 | 2.97 (reused from evaluation-v1) | $0.0197 | 25/25 calls (100%) |

## Chart questions: metadata and image modes

Evidence mode is the frozen workload tag. Engine chart status is the observed runtime mode; Text RAG remains passage-only.

| Mode | Questions | Engine C/P/W/U/other | Text RAG C/P/W/U/other | Engine chart status |
| --- | ---: | ---: | ---: | --- |
| image | 17 | 16/0/0/1/0 | 5/2/2/8/0 | ok 17 |
| metadata | 8 | 7/0/1/0/0 | 1/0/1/6/0 | metadata_only 8 |

Text RAG answers and judgments were reused from the validated prior evaluation. Its displayed latency and cost are historical baseline measurements; engine latency and cost are fresh for this version.


## Numerical questions: direct and linked evidence

Groups use only the frozen question subcategory: semantic_linked_measurement is linked; all other numerical subcategories are direct calculation.

| Group | System | Questions | Grades C/P/W/U/other | Median seconds (timing source) |
| --- | --- | ---: | ---: | ---: |
| direct_calculation | Grounded engine | 22 | 21/0/1/0/0 | 4.97 (fresh) |
| direct_calculation | Text RAG | 22 | 3/0/1/18/0 | 1.73 (reused from evaluation-v1) |
| semantic_linked_measurement | Grounded engine | 8 | 4/1/1/2/0 | 12.35 (fresh) |
| semantic_linked_measurement | Text RAG | 8 | 3/3/1/1/0 | 3.27 (reused from evaluation-v1) |

## Selected answer routes by category

Counts come from saved evaluator traces. Answer routes include selected steps even when execution failed or the response was a clarification, so they are attempted-route counts, not successful-answer counts. All routes also include physical retrieval/context operations.

| Slice | System | Answer routes | All recorded routes |
| --- | --- | --- | --- |
| Overall | Grounded engine | N_ORDER 7, N_POST 15, P05 56, P05_POST 3, P06 14, P06_POST 6 | N_ORDER 7, N_POST 15, P05 74, P05_POST 3, P06 51, P06_POST 6 |
| Overall | Text RAG | none | P06 80 |
| Numerical | Grounded engine | N_ORDER 7, N_POST 15, P05 2, P05_POST 3, P06_POST 6 | N_ORDER 7, N_POST 15, P05 8, P05_POST 3, P06 9, P06_POST 6 |
| Numerical | Text RAG | none | P06 30 |
| Chart | Grounded engine | P05 33 | P05 43, P06 8 |
| Chart | Text RAG | none | P06 25 |
| Semantic | Grounded engine | P05 21, P06 14 | P05 23, P06 34 |
| Semantic | Text RAG | none | P06 25 |

## Offline estimator replay

| Slice | Answer operations | Fully equivalent | Exact fastest route | Within 20% | Median regret | Mean regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 101 | 101/101 | 93/101 (92%) | 97/101 (96%) | 1.000× | 1.017× |
| Numerical | 33 | 33/33 | 25/33 (76%) | 29/33 (88%) | 1.000× | 1.052× |
| Chart | 33 | 33/33 | 33/33 (100%) | 33/33 (100%) | 1.000× | 1.000× |
| Semantic | 35 | 35/35 | 35/35 (100%) | 35/35 (100%) | 1.000× | 1.000× |

### Predicted milliseconds

Route ranking and predicted time accuracy are separate measurements. The active model was reused after verifying unchanged physical operators. It was not retrained for this workload.

| Slice | Route observations | Median absolute error | Mean absolute error | Median percentage error |
| --- | ---: | ---: | ---: | ---: |
| Overall | 200 | 7.91 ms | 37.05 ms | 399.2% |
| Numerical | 64 | 4.49 ms | 14.12 ms | 435.6% |
| Chart | 66 | 7.68 ms | 45.07 ms | 318.2% |
| Semantic | 70 | 23.35 ms | 50.45 ms | 465.7% |

Absolute time predictions remain poorly calibrated on this resident-index replay, despite good route ranking. A high fastest-route rate does not establish accurate millisecond predictions.

Offline physical route timings are separate from answer generation, query compilation, and network latency.

- One deterministic shuffled measurement pass per captured answer operation, including a fresh measurement of the selected route. Only eligible primary routes are included; scan reference paths are excluded. Timings are descriptive single-pass local observations, not repeated benchmarks, cold-start times, or inference latency. Estimate error is calculated only when a replayed route's signature matches the captured answer operation.


### Physical replay route distribution

Counts are captured selected answer operations, eligible primary routes and successful route measurements.

| Slice | Route | Selected | Eligible | Measured |
| --- | --- | ---: | ---: | ---: |
| Overall | N_ORDER | 7 | 20 | 20 |
| Overall | N_POST | 15 | 22 | 22 |
| Overall | P05 | 56 | 70 | 70 |
| Overall | P05_POST | 3 | 9 | 9 |
| Overall | P06 | 14 | 70 | 70 |
| Overall | P06_POST | 6 | 9 | 9 |
| Numerical | N_ORDER | 7 | 20 | 20 |
| Numerical | N_POST | 15 | 22 | 22 |
| Numerical | P05 | 2 | 2 | 2 |
| Numerical | P05_POST | 3 | 9 | 9 |
| Numerical | P06 | 0 | 2 | 2 |
| Numerical | P06_POST | 6 | 9 | 9 |
| Chart | N_ORDER | 0 | 0 | 0 |
| Chart | N_POST | 0 | 0 | 0 |
| Chart | P05 | 33 | 33 | 33 |
| Chart | P05_POST | 0 | 0 | 0 |
| Chart | P06 | 0 | 33 | 33 |
| Chart | P06_POST | 0 | 0 | 0 |
| Semantic | N_ORDER | 0 | 0 | 0 |
| Semantic | N_POST | 0 | 0 | 0 |
| Semantic | P05 | 21 | 35 | 35 |
| Semantic | P05_POST | 0 | 0 | 0 |
| Semantic | P06 | 14 | 35 | 35 |
| Semantic | P06_POST | 0 | 0 | 0 |

## Remaining gaps

- Grounded engine complete grades: 71/80 (88.8%).
- Linked measurement questions complete: 4/8.
- Compared with the same frozen v1 questions, charts improved from 19/25 to 23/25 and semantic answers from 22/25 to 23/25. Numerical completeness stayed at 25/30.
- Direct calculations remain 21/22 complete. Linked evidence is 4/8, with missed aggregate/source context, irrelevant linked examples and drafts rejected by numerical support checks.
- Some individual linked questions regressed while others improved. The aggregate numerical score alone does not establish regression-free behavior.
- All six routes occur, but P05 is 56/101 selected steps (55.4%) and P05_POST has only three uses, below the four-use target. No routing quota was added.
- This curated 80-question demonstration does not represent all papers or user questions.
- Scores are comparisons against the frozen reference set and should not be read as a controlled comparison with older question collections.

## Limitations

- This is a curated 80-question demonstration set, not a representative sample of all papers or questions.
- Grades come from an automatic source-grounded judge and are not human gold labels.
- Broad discovery may cite multiple papers, but the workload does not request cross-paper numerical pooling.
- Known answer cost excludes query-embedding charges and tracked chat calls whose provider usage omitted a cost; see call coverage above. No unknown costs are estimated.
- Route replay measures physical operators separately from synthesis, query compilation, and network latency.
