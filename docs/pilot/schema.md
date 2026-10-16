# Evidence schema v0

This is the executable logical design used by the five-paper planning fixture. [pilot.sql](../../schemas/pilot.sql) defines nineteen normalized entity/link tables in SQLite for independent reference checks. The future engine will implement equivalent records, relations and access paths in RocksDB and FAISS.

## Entity boundaries

- **Corpus generation and paper:** freeze source version, URL and PDF hash. `year` in the fixture means the arXiv first-submission year, not conference publication year. A later ingestion schema can represent both explicitly.
- **Method and configuration:** one method may have several models, prompting policies and input modalities. Human references are explicitly typed and excluded from agent rankings by default.
- **Benchmark and evaluation context:** separate benchmark identity from task population, subset, aggregation and evaluator/protocol. Unknown exact task sets/evaluator revisions remain null. A shared context here identifies a source reporting scope, not proof that every externally reported baseline used the paper's own setup.
- **Metric and observation:** preserve measurement definition, units, direction, raw string, normalization factor and printed decimal places. Store normalized decimal text in this reference fixture to avoid binary rounding as the source of truth. Production numeric keys require an order-preserving encoding and an explicit precision/tie policy.
- **Evidence and links:** retain PDF page, table/section label and row/column locator independently from the normalized measurement. Many measurements may share a table region; method configuration evidence and method-text links remain explicit.
- **Conflicts:** keep conflicting source claims as separate observations with unresolved conflict membership. Source-local lookup can quote one specified location; canonical-answer queries must resolve or disclose the conflict.
- **Text and capability labels:** this fixture includes short Codex paraphrases of selected method sections, explicitly labeled as paraphrases. They are not the final extracted text corpus. Predicate labels have an evidence reference, policy/version and annotation status.
- **Extraction manifest:** records the bounded regions inspected. The fixture does not claim complete tables, complete PDFs or a measured extraction recall.
- **Embedding references and chart series/points:** contracts are present, but these tables are empty. No vectors or digitized chart values are fabricated.

All five papers have selected evidence. The populated fixture has 39 observations, 29 method configurations, eight source-local evaluation contexts, five metric definitions and one unresolved source conflict. The fixture is real-source data, not synthetic. The planned 50K generator must populate the same entity relationships and truth/unknown/conflict fields.

**Production correction identified during review:** preserve this v0 fixture as a source-local reference, but separate a reporting group from verified experimental comparison scope in M1. Externally reported baseline claims and a paper's own runs cannot inherit equivalence from sharing an `evaluation_context` reporting row. Neither the fixture's table count nor its current entity boundaries are frozen production requirements. See [plan-review.md](../design/plan-review.md).

## Example: why this exceeds a small score table

```text
Agent-E configuration
  -> method evidence: hierarchical planner/browser architecture, page 1
  -> evaluation: WebVoyager, 643 reported tasks, live sites, date edits described
  -> Table 3 overall SR claim: raw 73.1, normalized 73.1 percent, page 10
  -> prose overall SR claim: raw 73.2, normalized 73.2 percent, page 3
  -> unresolved conflict linking both claims
  -> successful-task duration: 150 seconds
  -> failed-task duration: 220 seconds
  -> model snapshot: not audited, remains unknown
```

The prototype can look up the printed table score and warn about the conflict. It cannot silently call the table/prose discrepancy a rounding correction. It also cannot compare this WebVoyager score directly with a WebArena percentage.

SteP's mean success entry `0.33` is stored with raw unit `ratio` and factor `100`, yielding `33` percent while retaining its coarse precision. Its `10.0` action-count value becomes another observation under a different metric. Do not infer that fewer actions means higher quality, or average per-site percentages as though every site has the same task count.

## Intended physical layout

| Logical purpose | RocksDB key/access path |
| --- | --- |
| Primary entity/observation lookup | `entity/<type>/<id>` |
| Benchmark/context/metric filters | `posting/<field>/<canonical-value>/<observation-id>` or measured compact posting blocks |
| Method evidence join | `config-text/<config-id>/<chunk-id>` |
| Configuration-to-measurement join | `config-observation/<config-id>/<observation-id>` |
| Ordered numerical selection | `score/<policy>/<context>/<metric>/<encoded-value>/<id>` |
| Covering aggregation/range scan | Key above plus compact required filter/score/provenance payload |
| Semantic decision cache | `predicate/<generation>/<policy-hash>/<config>/<evidence-hash>` |
| Precomputed summary | `summary/<generation>/<scope-policy>/<group>` with sufficient aggregates and coverage/provenance |
| Full query cache | `query-cache/<generation>/<canonical-query-and-policy-hash>` |
| Vector mapping | `vector-map/<index-generation>/<position>` |

FAISS positions map to stable entity IDs. Deletions/rebuilds cannot silently renumber evidence. All record/index writes within RocksDB use an atomic batch; cross-file publication uses a completed generation manifest. Do not rebuild a full FAISS subset index per request without accounting for that construction cost.

## Query contract

Before physical planning, a query must specify:

1. Output unit: observations, configurations, distinct methods, or evidence chunks.
2. Structured filters and source/corpus scope.
3. Comparison policy: required equal controls, intentionally varying controls, handling of unknowns and conflicts.
4. Ranking expression: numerical metric/direction or a specified semantic scoring function.
5. Aggregation population/weighting, tie policy and dedup policy.
6. Optional semantic predicate with evidence scope and evaluation policy.
7. Exact or approximate output contract.

Unknown metadata cannot pass a strict equality constraint simply because another record also has null. Different benchmark task counts are a concrete reason to reject equivalence. Equal counts alone do not establish identical tasks or evaluators. Reported baselines and internally replicated results must remain distinguishable.

The reference query fixture explicitly scopes its arithmetic/rankings to printed table claims. It does not assert general experimental comparability across the five papers. `COUNT` is configurations only where specified. The descriptive mean in Q17 is not pooled benchmark accuracy.

## Validation and limitations

Run `python scripts/build_pilot_fixture.py` and `python scripts/validate_pilot.py` from the repository root with a Python installation. The first script rebuilds the transcribed fixture; it does not download or extract the papers. The second verifies hashes, foreign keys, source page bounds, decimal normalization, conflict membership and expected reference answers.

The transcription/labels were audited by Codex against source text and rendered result tables. Independent human annotation remains pending. Page/table/row/column locators are populated; cell bounding boxes and crop paths are a later ingestion task. This is sufficient to test the schema and reference expectations, but not to claim automatic extraction quality.
