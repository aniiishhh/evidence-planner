# Frozen authored-text vector evaluation

The planner changes execution strategy with metadata selectivity and accuracy contracts. On 40 nonempty real-paper exact searches at k=5, it chooses P05 subset search 24 times, P06 global search 8 times and P08 exhaustive IVF 8 times. Every exact physical execution agrees after the [stable scoring repair](vector-scoring-repair.md). This is cost routing on a deliberately varied workload, not randomized plan rotation.

![Chosen route shares](figures/vector-route-distribution-v1.png)

## Workload and checks

The [protocol](../evaluation/vector-protocol-v1.json) and [requests/index hashes](../evaluation/vector-workloads-v1.json) were committed before cost fitting. Eight calibration and eight held-out questions were authored as text, then genuinely embedded with `qwen3-embedding-4b`. These are fresh agent-authored operator probes, not human relevance labels and not corpus-vector self queries. Both splits search each of three indexes: 18,153 real-paper chunks, and 20,574/20,181 configurations from the 50K-observation mock seeds 20261/20267. The latter reuse vectors exactly for 384 distinct description inputs; duplicates are not independent semantic examples.

Each question has six metadata filter regimes. Calibration uses all-data, common/rare labels and small/median/large papers. Evaluation adds different paper quantiles, a paper+label intersection and an absent label. Filter choices use counts and lexical IDs, never winners or similarities. All-data is a shared anchor. A single mock label creates identical eligible populations with distinct metadata overhead, which is retained and explicitly identified.

There are **144 calibration requests and 288 held-out requests**, including exact k=5/23 and four contracts at k=5. Across calibration, alternative executions and selected-plan repeats, **18,720 physical executions** were checked. Search alternatives get one warmup and five measured repetitions in shuffled order. Selected-query totals include planning, query-vector normalization, execution and RocksDB result hydration. Embedding is separate: the 16-text fresh request took 1,103.7 ms. Repeated timings and contracts do not add independent questions.

P05 supplies the exact filtered reference, independently checked against NumPy scores, eligible membership, result count and kth boundaries with 2×10⁻⁵ float32 tolerance. Every exact alternative must also match stable reference IDs. Strict ID recall is primary for approximate paths; content and boundary-score diagnostics are additional measurements, not replacements for failed ID recall. All raw timings and failures remain in `artifacts/evaluation/vector-v1/`.

The [fitted models](../evaluation/vector-fitted-model-v1.json) were frozen before any held-out timing. Exact operator coefficients are nonnegative. ANN setup/work regressions and mean recall use calibration rows only, on the same named index. Each seed is a separate robustness track with its own calibration; this does not claim held-out dataset transfer.

## Measured routing and latency

The table excludes eight deliberately empty cases per track, leaving 40 nonempty cases per contract. Full results include them separately and grouped by template in [the JSON](vector-evaluation-v1.json).

| Track, exact k=5 | Chosen routes | Measured fastest routes | Within 10% of fastest | Planner total / best fixed total | Best fixed / planner |
| --- | --- | --- | --- | --- | --- |
| Real papers | P05:24, P06:8, P08-all:8 | P05:6, P06:8, P08-all:26 | 30/40 | 45.57 / 87.86 ms | 1.93× |
| Mock 20261 | P05:24, P06:16 | P05:19, P06:16, P08-all:5 | 37/40 | 111.28 / 388.61 ms | 3.49× |
| Mock 20267 | P05:24, P06:16 | P05:19, P06:16, P08-all:5 | 38/40 | 92.49 / 385.96 ms | 4.17× |

Best fixed means the fastest single universally permitted variant for the entire stated workload, chosen in hindsight. It includes hydration; the planner also pays selection overhead. This is not a comparison to the per-query hindsight oracle. Results do not establish arbitrary-workload speedups.

On real papers, allowing approximation without a recall target changes the selected mix to P05:24, HNSW:8 and partial IVF:8. Its selected mean strict recall is **87.5%**, versus **100%** for exact mode. The mock unconstrained mixes choose P05:24/HNSW:16, with selected mean recalls **79%** and **70%**. Their lower latency is not an accuracy-preserving optimization.

With a 90% *calibration mean* target, real-paper choices become P05:24, P06:8, IVF-32:8. Selected mean held-out recall is 99.5%, but one request reaches only **80%**: the text-only-method question filtered to captions. It remains a recorded failure to reach the per-query target; the API never promises that a calibration average bounds every query. The 99% mean target excludes that partial-IVF variant based on calibration and uses exhaustive IVF instead. Exactness remains the default.

Variant suffixes match the existing sweep IDs: `P07-4` uses HNSW efSearch=16, `P07-32` uses efSearch=32; their nprobe parameter is irrelevant to HNSW. IVF variants probe 4, 32 or all 64 lists. Full parameter dictionaries are preserved.

![Recall and latency](figures/vector-recall-latency-v1.png)

## Estimation limitations and resources

For exact k=5, median execution-plus-hydration regret is 1.0 on all three tracks. P95 regret is 1.23 on real papers, 1.10 on mock 20261 and 1.07 on mock 20267. The model still underselects exhaustive IVF for small real-paper filters: it wins 26 cases but is selected only 8 times. Many differences are small; ten real-paper cases exceed the 10% practical-tie threshold. These misses remain visible instead of changing route counts after evaluation.

Candidate absolute relative cost error has median/p95 **22%/113%** on real-paper exact k=5, **24%/71%** and **24%/65%** on the two mocks. Unconstrained approximate estimates are worse: real-paper p95 error is 467% and p95 regret 2.12. Independence-based expansion estimates and a two-feature ANN model do not fully model rank correlation, duplicate ties or rare-filter graph traversal. Future estimation improvements require new confirmation workloads; these held-out results cannot be reused as untouched test data.

FAISS uses four CPU threads. Existing ANN files were preloaded and hashed, not rebuilt for the corpus. Resource opening took about 81–105 ms before ANN loads; actual HNSW/IVF loads took roughly 13–23 ms each. Each complete vector generation, including three indexes, vectors and metadata, occupies approximately 775–866 MB. Warm-process peak RSS reached about 2.27 GB across sequential tracks and includes previous work/reference state. OS caches were uncontrolled: none of these are cold-disk measurements. Model/API latency and source ingestion are outside local search timing. Construction evidence remains in the original generation descriptors; this study measures reuse of those existing indexes.

## Runtime and reproduction

The dashboard now loads these vector costs alongside the separately frozen numerical/hybrid model. Activation requires a complete matching evaluation, unchanged implementation/model/report/workload hashes and unchanged vector **and ANN graph files**. A rebuilt graph with the same core embedding hash cannot silently inherit the quality evidence. Older development reports remain intact.

```sh
uv run python scripts/embed_mock.py --seed 20261
uv run python scripts/embed_mock.py --seed 20267
uv run python scripts/freeze_vector_workloads.py
uv run python scripts/evaluate_vectors.py --phase calibration
uv run python scripts/evaluate_vectors.py --phase fit
uv run python scripts/evaluate_vectors.py --phase evaluation
uv run python scripts/evaluate_vectors.py --phase summary
uv run --no-project --python 3.12 --with matplotlib==3.10.7 python scripts/plot_vectors.py
uv run evidence serve --warm-ann
```

Complete checkpoints are reused only with matching bindings. Changed data, implementation or protocol requires a preserved new run/version. Existing descriptors and source/corpus embedding commands are prerequisites. Runtime/API checks confirm P05/P06/P08 exact and P07/partial-P08 approximate routes. The browser natural-language example returns five cited passages with the advanced controls closed and exactly three examples visible. All **64 pytest tests** and Ruff checks pass; figures were visually inspected.

This completes the current vector cost/nearest-neighbor evaluation, not source answer accuracy, final cache/reuse evaluation or the full project. The [numerical/hybrid route audit](routing-audit-v1.md) and this study provide complementary crossover evidence. Source QA, chart/diagram quality, contextual method links and the remaining end-to-end baselines remain active work.
