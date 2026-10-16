# First-step results

Completed October 14, 2026. Scope: expand candidate query methods and cost estimation; select and inspect five papers; draft a connected executable schema and source-grounded queries; validate a small reference fixture. Stop before building the production engine or running planner benchmarks.

## What is ready

| Deliverable | Result |
| --- | --- |
| Selected papers | Five PDFs downloaded, explicit versions pinned, SHA-256 hashes recorded. |
| Connected schema | Nineteen tables covering entities, evidence, links, contexts, conflicts, annotations and later vector/chart contracts. |
| Source fixture | 39 numerical claims, 29 configurations, eight evaluation contexts, five metrics, five method-text paraphrases. |
| Query workload | 18 examples: 14 executed SQL references, three executed rejection/abstention guards, one pending semantic retrieval contract. |
| Correctness checks | All 17 executable query/guard checks pass; PDF hashes, foreign keys, normalization and source page bounds pass. |
| Query-method design | Twelve candidate plan families, retaining all seven relevant Q&A suggestions, plus join variants. |
| Cost-estimation design | Work functions, per-plan terms, required statistics, calibration/test splits, cache/index accounting and regret metrics. |

The result files are [paper-manifest.json](../../data/pilot/paper-manifest.json), [fixture.json](../../data/pilot/fixture.json), [queries.json](../../data/pilot/queries.json) and [reference-results.json](../../data/pilot/reference-results.json). The executable schema is [pilot.sql](../../schemas/pilot.sql). Read [schema.md](schema.md) and [query-methods-and-costs.md](query-methods-and-costs.md) for the design.

## The five papers and why they were selected

| Paper/version | Selected evidence | Purpose |
| --- | --- | --- |
| [WebArena, 2307.13854v4](https://arxiv.org/abs/2307.13854v4) | Table 2, PDF page 8; method setup page 7 | Prompt/model configurations, human exclusion, controlled ablation arithmetic. |
| [SteP, 2310.03720v4](https://arxiv.org/abs/2310.03720v4) | Table 1, page 7; setup page 6 | Hierarchical policy evidence, ratio/percent normalization, action counts and task-set differences. |
| [AgentOccam, 2410.13825v2](https://arxiv.org/abs/2410.13825v2) | Table 2, page 8; method/setup page 7 | Replicated versus externally reported baselines, same-model method comparisons, evaluator provenance. |
| [Agent-E, 2407.13032v1](https://arxiv.org/abs/2407.13032v1) | Table 3, page 10; claim page 3; architecture page 1 | Hierarchical agent, multiple metrics, conflicting values and a different benchmark. |
| [VisualWebArena, 2401.13649v2](https://arxiv.org/abs/2401.13649v2) | Table 3, page 8; methods page 7 | Text/caption/vision configurations, ties and benchmark compatibility boundaries. |

These are related browser-agent papers with useful overlap and deliberate negative cases. They seed a wider roughly 100-paper corpus; five papers do not establish its eventual size or extraction quality. Results below refer to the pinned PDFs, not today's agent leaderboards.

## Findings that changed the design

**Version identity matters.** During inspection, WebArena v1 had a different headline result than v4, and the early version of the SteP identifier was titled HeaP. The selected corpus uses the verified final versions above; early downloads are retained only under `artifacts/development-history/paper-version-audit`. Paper IDs without versions are insufficient evidence identifiers.

**Benchmark names alone are insufficient.** SteP Table 1 and setup describe 804 WebArena tasks; AgentOccam describes 812 and evaluator corrections. Equalizing their benchmark names would erase relevant experimental differences. The fixture's rejection guard catches the known task-count mismatch and retains unknown task-set/evaluator IDs. Agent-E is evaluated on WebVoyager and must not enter an unqualified WebArena ranking.

**Sources can disagree internally.** Agent-E Table 3 prints 73.1% overall, while pages 3 and 15 claim 73.2%. The fixture stores a table claim and a prose claim linked by an unresolved conflict. A source-local question can ask what Table 3 prints; a canonical answer must disclose or resolve the discrepancy.

**Reported precision and aggregation matter.** SteP's Table 1 prints mean success as `0.33`, while its abstract reports a more precise percentage. The fixture converts the printed ratio to percent without inventing precision or assuming every aggregate is the same task-weighted statistic. Action counts, elapsed time and success rates are different metrics.

**Table provenance does not make baseline protocols identical.** AgentOccam labels its replications and distinguishes externally reported AWM/WebPilot values. Agent-E changes some fixed task dates. The schema retains origin and protocol notes; the fixture's source-local rankings do not imply all listed runs used identical experimental conditions.

## Example results from the executable references

| Query | Verified result | Interpretation |
| --- | --- | --- |
| Q02, GPT-4 CoT UA-hint ablation | 14.41 − 11.70 = 2.71 percentage points | Arithmetic over WebArena's printed configuration scores. |
| Q05, internally evaluated AgentOccam comparison | 43.1%, 33.3%, 16.5% | AgentOccam, SteP-replication, WebArena-replication in that source. |
| Q06, AgentOccam versus SteP-replication | 9.8 percentage points | Printed-score difference, not relative percent. |
| Q07/Q13, Agent-E overall score | Table lookup: 73.1%; canonical query abstains | Unresolved 73.1/73.2 source conflict remains visible. |
| Q09, selected VisualWebArena machine rows | GPT-4V SoM 16.37%; GPT-4V 15.05% | Source-local numerical ranking. |
| Q11/Q12, inappropriate comparisons | Rejected | Task-set equivalence and benchmark mismatch checks. |
| Q15, decomposed-control predicate plus numerical ranking | SteP, 33% at printed table precision | Reference join over three frozen audited labels, not measured semantic model accuracy. |

## Cost estimation: what we will measure next

Use calibrated operation models for scans, posting intersections, batched fetches, vector scoring, joins and semantic calls. Candidate costs include planning, ID mapping, residual filtering and evidence hydration. Global exact Flat searches charge full vector work for every expansion. Ordered scans estimate rejected candidates and duplicates before stopping. ANN estimates use measured visits/list sizes, with separately evaluated recall.

P11/P12 add repeated-workload experiments with versioned invalidation and build/maintenance/storage costs. Do not compare a hot cached answer to a cold uncached query without reporting that distinction. The full specification includes per-plan formulas and a held-out measurement protocol.

**No cost coefficients or speedups are claimed.** There is not yet a RocksDB engine, FAISS index, model-based semantic evaluator, ANN recall measurement or query planner benchmark. SQLite here is an independent reference to establish query meaning and expected answers. The five papers and fixture are intentionally small and partly annotated, not the 50K mock dataset.

The next implementation milestone can use these fixtures to build and compare P01–P06, then the hybrid orders and the approximate/cache alternatives. Work is stopped at this first-step result as requested.
