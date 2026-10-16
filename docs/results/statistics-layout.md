# Statistics layout and RocksDB read amplification

October 15, 2026. This storage correction was developed using calibration data before fitting final costs or collecting evaluation timings.

The 50K source-shaped index had one 23,526,192-byte JSON statistics value. Profiling and RocksDB counters showed repeated block decompression during tiny entity lookups. A selected comparison-scope lookup repeatedly took about 2.05 ms, although its returned value was only 249 bytes. Observation/predicate reads were much cheaper. Changing cache capacity alone did not correct the observed behavior, including an explicit 128 MiB cache experiment.

New builds store group statistics under separate `statistics/<scope>/<metric>/` keys. `meta/stats` becomes a small directory count, with an explicit `per-group-v1` layout marker. Startup reconstructs the same in-memory statistics and rejects an incomplete directory. Canonical observations, indexes, query semantics and count/histogram contents are preserved. Readers retain compatibility with the original monolithic layout; old immutable indexes are not rewritten.

The same selected-key microbenchmark measured about **0.0013 ms** after the layout change, with the original **8 MiB** block-cache capacity. This is a repeated calibration-key diagnostic, not a general workload speedup or cold-storage result. Full planner experiments use the corrected layout, and all sixteen request lists were checked for exact equality with their original freeze.

Two preliminary calibration runs remain in `artifacts/evaluation/v1/development-history/`: one interrupted to correct alternative-plan result-construction accounting, another interrupted after exposing this physical storage problem. Neither fitted the final models or collected evaluation timings. Raw diagnostics, partial/complete cases and the original workload descriptors remain available.

The implementation follows the binding's actual cache/column-family semantics rather than assuming that supplying a cache option changes an already-open index. [RocksDict table options](https://github.com/rocksdict/rocksdict/blob/main/_autodocs/api-reference/table-options.md) and [option loading](https://github.com/rocksdict/rocksdict/blob/main/_autodocs/api-reference/options.md) were checked through Context7 and the installed API. The diagnostic caches retain explicit Python ownership for their documented lifetime requirement.

Tests verify exact statistics round trips, legacy loading and refusal of a truncated statistics directory. The final workload manifest records the new physical layout independently of canonical data hashes.
