# Controlled schema and nested scaling audit

October 15, 2026. This audits the current controlled generator; it does not relabel that generator as a realistic sample of published papers.

Both seed-510 and seed-911 generations contain exactly 50,000 measurement claims, 2,500 configurations, four metrics and five reported runs per configuration. Methods/models are shared, and evidence, experiment runs, source conflict groups and comparison/reporting memberships remain explicit.

| Stored-data property | Seed 510 | Seed 911 |
| --- | ---: | ---: |
| Missing-modality observations | 480 | 580 |
| Paired source conflict groups | 22 | 30 |
| Distinct configuration descriptions | 240 | 240 |
| Configuration records | 2,500 | 2,500 |

Repeated text is not additional embedding diversity. Embedding inputs should be deduplicated by exact text/model/template settings, with configuration-to-vector links retained. The current 18,153-chunk real-paper index remains a separate genuine embedding experiment.

The audit measures metric counts, raw/normalized unit pairs, printed precision, observations per paper/configuration/evidence, configurations per method, known repeated-result identities, and achieved modality/score correlations. It validates namespace separation and conflict identity/membership instead of trusting a field labeled conflict. Detailed numbers and per-scale fingerprints are in `nested-dataset-audit.json`.

## Nested scales

`audit_datasets.py --write-subsets` derives 1K, 10K, 25K and 50K views from each original 50K generation. It does not regenerate scores at smaller sizes. Retained observation records are byte-equivalent after canonical JSON serialization. Every smaller ID set is contained in the larger one.

Selection is round-robin over the five controlled scopes, using a fixed shuffled configuration-ID order. Each selected configuration retains its complete twenty-claim block, metric/run fan-out and paired source conflicts. Related entities are pruned by references. The selection never inspects numerical answers, and the resulting small-sample selectivity/correlation is measured rather than assumed.

A genuinely source-informed realistic workload remains separate work. Source distributions must be estimated from development papers, and automatic linking's selection/quality bias must be disclosed. The existing five regimes deliberately control correlation to demonstrate access-path crossovers; they are not a claim about real-paper population frequencies.

```sh
uv run python scripts/audit_datasets.py --write-subsets
```
