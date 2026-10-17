# Chart interpretation for stored metadata: small development test

On 2026-10-17, three Voyager VLMs interpreted two existing chart crops. **Gemma4-31B matched all tested structured metadata fields on both charts.** Both Qwen models made comparison errors. This supports a task-specific candidate choice, not a general accuracy claim or a production model change.

## What was tested

- BAGEL Figure 3 (page 5): two grouped-bar panels with different metrics, categorical axes, legend mappings, average comparisons and categories where BAGEL loses.
- AutoWebWorld Figure 5 (page 8): dual-axis lines, metric-to-axis mappings, grounding conditions, colors/styles/markers, overall versus monotonic trends, ordering changes and limits on conclusions.

Each model received the same source crop, caption, task and schema description: temperature 0, reasoning none, 2,600 output tokens, gateway add-ons off. Six calls total; no additional inference was used for formatting recovery. The prompts requested specific interpretation fields and supplied candidate labels, but did not supply scoring answers. This is a guided metadata task, not unconstrained schema discovery. References were frozen before requests and use agent visual annotations, not independent human gold. Both charts were previously inspected development examples.

## Results

| Model | Structured checks correct | Charts with every structured check correct | Mean request time |
| --- | ---: | ---: | ---: |
| Gemma4-31B (`gemma4-31b-it`) | 88/88 | 2/2 | 17.9 s |
| Qwen3-VL-32B (`qwen3-vl-32b`) | 84/88 | 1/2 | 20.0 s |
| Qwen3.6-27B (`qwen36-27b`) | 84/88 | 0/2 | 28.9 s |

There are 36 bar-chart checks and 52 line-chart checks per model. These are correlated field checks on **two charts**, not 88 independent graph examples. Latencies are means of two requests, not a throughput benchmark. Scores cover typed fields only; they do not certify free descriptions.

The first parser rejected three responses containing valid JSON wrapped in Markdown fences: both Gemma responses and Qwen3.6's line response. Removing only the outer fence recovered schema-valid objects from all six original responses. No claims were repaired and no model was called again. The parser now requires a completed response and exactly one JSON object; truncation, extra prose and arrays are rejected. Original strict results and frozen code remain preserved alongside the audited results.

## Actual interpretation errors

The BAGEL ToolQA counterexamples are **AirBnB, GSM8K and Yelp**. Qwen3-VL incorrectly listed Agenda and DBLP, recovered GSM8K and Yelp, and missed AirBnB. Qwen3.6 recovered AirBnB and Yelp but missed GSM8K. Gemma recovered all three. BAGEL has a higher Average in both panels; that does not mean it wins every category or justify pooling different metrics.

For the dual-axis chart, Qwen3.6 falsely reported no within-metric ordering changes. Its prose also claimed grounding stays higher throughout, treated the last labeled right-axis tick as the full axis range, and asserted unsupported relative plateau timing. Qwen3-VL passed all line-chart typed checks but still overclaimed in prose that grounding stays higher after particular steps. Gemma's inspected claims were supported by the source. This separate prose review is an agent source check, not blanket validation of every generated sentence or independent human review.

## What this means for ingestion

**Gemma is the current candidate for chart structure and qualitative metadata; Qwen3.6 remains the numerical-extraction candidate from the [earlier four-region pilot](vlm-quick-v1.md).** Different task strengths are plausible. A staged combination still needs testing before corpus-wide activation; model agreement alone is not validation.

Save atomic, source-linked records: panel, metric, axis and scale, series identity, condition, legend appearance, supported comparisons, missingness and extraction provenance. For example, the line chart has Steps on x, Coordinate Reward on the left axis and Total Reward on the right. Four series associate those metrics with grounding conditions and line/marker styles. Their overall increase is distinct from strict monotonicity. No visible error bars do not establish zero variance.

RocksDB should retain those records and source links, with exact values or explicitly approximate chart points handled separately. FAISS descriptions should be composed from checked structured fields. Keep unchecked model narratives as candidate notes so an attractive but false summary does not become retrieval metadata.

Two development metadata examples are saved with paper/page/crop hashes and model provenance. They use region-level anchors; series-specific pixel anchors are not implemented. **No active RocksDB/FAISS data, runtime model or corpus ingestion was changed.** The ten-region ingestion milestone remains unfinished.

## Artifacts and verification

- [Machine-readable summary](chart-metadata-v1.json).
- [Raw protocol and responses](../../artifacts/evaluation/chart-metadata-v1/manifest.json), [audited outputs](../../artifacts/evaluation/chart-metadata-v1/normalized-results.json), [separate prose review](../../artifacts/evaluation/chart-metadata-v1/prose-source-review.json), and [candidate records](../../artifacts/evaluation/chart-metadata-v1/metadata-candidates.json).
- Original `results.json` and `run-script-frozen.py` preserve the first parser/code binding. `normalization-audit-script.py` records the subsequent formatting-only audit.
- Verification: 158 tests passed; Ruff and `git diff --check` passed. Six new parser cases cover accepted formatting and rejection of incomplete or extra content. These checks validate code behavior, not general chart understanding.
