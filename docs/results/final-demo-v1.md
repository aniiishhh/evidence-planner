# Final demo results

Evaluation manifest: `a2efac0628afe754eeb8682202bad25535b15b86fca886bc3763bb905b08f013`.

## Answers, latency, and known cost

Grade columns are complete / partial / wrong / unanswered / other.
Cost is the sum of provider-reported tracked answer-chat costs; coverage counts tracked chat calls with a reported cost.
Latency is end-to-end per-question time under concurrent inference and is descriptive.

| Slice | System | Questions | Grades C/P/W/U/other | Median seconds | Known answer cost | Cost coverage |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Overall | Grounded engine | 80 | 66/6/3/5/0 | 6.23 | $0.1726 | 287/287 calls (100%) |
| Overall | Text RAG | 80 | 37/5/5/33/0 | 2.00 | $0.0581 | 80/80 calls (100%) |
| Numerical | Grounded engine | 30 | 25/2/1/2/0 | 4.33 | $0.0917 | 96/96 calls (100%) |
| Numerical | Text RAG | 30 | 6/3/2/19/0 | 1.95 | $0.0220 | 30/30 calls (100%) |
| Chart | Grounded engine | 25 | 19/1/2/3/0 | 7.51 | $0.0367 | 96/96 calls (100%) |
| Chart | Text RAG | 25 | 6/2/3/14/0 | 1.67 | $0.0165 | 25/25 calls (100%) |
| Semantic | Grounded engine | 25 | 22/3/0/0/0 | 6.96 | $0.0442 | 95/95 calls (100%) |
| Semantic | Text RAG | 25 | 25/0/0/0/0 | 2.97 | $0.0197 | 25/25 calls (100%) |

## Chart questions: metadata and image modes

Evidence mode is the frozen workload tag. Engine chart status is the observed runtime mode; Text RAG remains passage-only.

| Mode | Questions | Engine C/P/W/U/other | Text RAG C/P/W/U/other | Engine chart status |
| --- | ---: | ---: | ---: | --- |
| image | 17 | 14/1/0/2/0 | 5/2/2/8/0 | ok 16, unavailable 1 |
| metadata | 8 | 5/0/2/1/0 | 1/0/1/6/0 | metadata_only 7, not_required 1 |

## Selected answer routes by category

Counts come from saved evaluator traces. Answer routes include selected steps even when execution failed or the response was a clarification, so they are attempted-route counts, not successful-answer counts. All routes also include physical retrieval/context operations.

| Slice | System | Answer routes | All recorded routes |
| --- | --- | --- | --- |
| Overall | Grounded engine | N_ORDER 7, N_POST 15, P05 53, P05_POST 2, P06 17, P06_POST 3 | N_ORDER 7, N_POST 15, P05 74, P05_POST 2, P06 59, P06_POST 3 |
| Overall | Text RAG | none | P06 80 |
| Numerical | Grounded engine | N_ORDER 7, N_POST 15, P05 2, P05_POST 2, P06 2, P06_POST 3 | N_ORDER 7, N_POST 15, P05 8, P05_POST 2, P06 13, P06_POST 3 |
| Numerical | Text RAG | none | P06 30 |
| Chart | Grounded engine | P05 30, P06 1 | P05 43, P06 12 |
| Chart | Text RAG | none | P06 25 |
| Semantic | Grounded engine | P05 21, P06 14 | P05 23, P06 34 |
| Semantic | Text RAG | none | P06 25 |

## Offline estimator replay

| Slice | Answer operations | Fully equivalent | Exact fastest route | Within 20% | Median regret | Mean regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 97 | 97/97 | 89/97 (92%) | 93/97 (96%) | 1.000× | 1.019× |
| Numerical | 31 | 31/31 | 23/31 (74%) | 27/31 (87%) | 1.000× | 1.058× |
| Chart | 31 | 31/31 | 31/31 (100%) | 31/31 (100%) | 1.000× | 1.000× |
| Semantic | 35 | 35/35 | 35/35 (100%) | 35/35 (100%) | 1.000× | 1.000× |

### Predicted milliseconds

Route ranking and predicted time accuracy are separate measurements. The active model was reused after verifying unchanged physical operators. It was not retrained for this workload.

| Slice | Route observations | Median absolute error | Mean absolute error | Median percentage error |
| --- | ---: | ---: | ---: | ---: |
| Overall | 192 | 8.02 ms | 38.53 ms | 414.7% |
| Numerical | 60 | 4.57 ms | 19.06 ms | 427.1% |
| Chart | 62 | 7.67 ms | 44.85 ms | 330.8% |
| Semantic | 70 | 23.27 ms | 49.61 ms | 441.3% |

Absolute time predictions remain poorly calibrated on this resident-index replay, despite good route ranking. A high fastest-route rate does not establish accurate millisecond predictions.

Offline physical route timings are separate from answer generation, query compilation, and network latency.

- One deterministic shuffled measurement pass per captured answer operation, including a fresh measurement of the selected route. Only eligible primary routes are included; scan reference paths are excluded. Timings are descriptive single-pass local observations, not repeated benchmarks, cold-start times, or inference latency. Estimate error is calculated only when a replayed route's signature matches the captured answer operation.

## Remaining gaps

- Complete-answer accuracy is 82.5%, below the earlier 90% aspiration. Metadata source resolution, a few visual requests, and linked numeric evidence still fail or miss required details.
- All six primary routes occur. P05 accounts for 53/97 selected traces (54.6%). P05_POST and P06_POST occur only 2 and 3 times, below the workload target of four uses each. Runtime routing has no quota.
- The smaller frozen set includes harder linked requests and new metadata questions. Its score cannot be treated as a controlled improvement or regression against older question collections.

## Limitations

- This is a curated 80-question demonstration set, not a representative sample of all papers or questions.
- Grades come from an automatic source-grounded judge and are not human gold labels.
- Broad discovery may cite multiple papers, but the workload does not request cross-paper numerical pooling.
- Known answer cost excludes query-embedding charges and tracked chat calls whose provider usage omitted a cost; see call coverage above. No unknown costs are estimated.
- Route replay measures physical operators separately from synthesis, query compilation, and network latency.
