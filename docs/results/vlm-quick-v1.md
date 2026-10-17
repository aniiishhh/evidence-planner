# Four-region VLM interpretation pilot

2026-10-17. This is a small development extraction comparison, not a general model ranking, full-corpus accuracy claim, or complete table/chart digitization evaluation. No answer-synthesis or LLM-grader call was used.

## Sources and equal first-pass inputs

Four source regions from existing development papers were rendered directly from the pinned PDFs at 288 dpi. All three models received identical images, source captions and tasks, without Docling transcriptions or reference answers:

| Region | Extraction task |
| --- | --- |
| WebArena, Table 2, page 8 | All eight rows and three SR columns; CoT/UA Hint indicators and human/machine distinction |
| WebVoyager, Table 1, page 7 | Seven Overall values, four uncertainties, starred method variants and evaluator conditions |
| BAGEL, Figure 3, page 5 | Four printed Average values across two panels; legend, panel and metric association |
| AutoWebWorld, Figure 5, page 8 | Four dual-axis curve endpoints, final step, axis and grounding-series association |

There are 44 numerical targets (including chart x endpoint and printed uncertainty values), plus label/unit/condition/structure checks: 124 fields in total. Table and printed chart values require exact decimal equality. Visual endpoint tolerances were declared as 0.03 coordinate-reward units and 0.10 total-reward units. Numeric equality and printed precision are distinct checks; all 35 accepted table number strings in the final diagnostic comparison preserve printed precision.

Initial protocol: temperature 0, reasoning effort none, 1,800 output tokens, native strict JSON schema, gateway add-ons off, up to three requests concurrently. Twelve initial calls completed in about 108 seconds of batch wall time. Request timings include provider/queue effects; this is not a hardware-isolated latency benchmark.

## Uniform first pass

| Model | Numerically correct targets | Complete source regions | Invalid/truncated requests |
| --- | ---: | ---: | ---: |
| qwen3-vl-32b | 39/44 | 3/4 | 1 |
| qwen36-27b | 35/44 | 2/4 | 0 |
| gemma4-31b-it | 28/44 | 2/4 | 2 |

Qwen3-VL read both tables and the annotated bar chart correctly. Qwen3.6 read both tables correctly, but returned null requested numbers for both charts. Gemma read WebArena and the bar chart correctly; its other two requests exhausted the output budget.

Inspection of cached raw outputs identified repeated whitespace during native constrained decoding. Qwen3-VL and Gemma stalled around a boolean field in the dual-axis response. Gemma's WebVoyager response contained the correct rows but stalled before closing the whole object. These incomplete outputs remain failures, not salvaged JSON answers. They demonstrate response-format reliability problems and cannot be attributed solely to visual-reading ability.

## Targeted response-format diagnostic

Made five follow-up calls only: three dual-axis requests, Gemma/WebVoyager and Qwen3.6/BAGEL. Same images, captions and extraction tasks; the schema was described in the prompt instead of enforced by the server, and parsed JSON was validated locally. These calls also explicitly permitted requested visual estimates. Therefore this diagnostic changes format guidance, not only a decoder flag; it does not isolate the exact cause of recovery.

The fallback condition is operational: an invalid/truncated request or a null requested numeric target. Populated predictions were not replaced because they disagreed with expected values. No remaining chart error received another retry. This policy was formulated during development after inspecting the first pass, not frozen as an independent held-out evaluation.

| Model | Correct numbers after diagnostic fallback | Complete regions | All fields | Mean seconds/region including initial and follow-up calls |
| --- | ---: | ---: | ---: | ---: |
| qwen36-27b | **44/44** | **4/4** | **124/124** | **22.2** |
| qwen3-vl-32b | 43/44 | 3/4 | 123/124 | 28.1 |
| gemma4-31b-it | 40/44 | 3/4 | 116/124 | 32.2 |

This second table combines the initial successful requests with targeted diagnostic fallbacks. It must not be described as four independent plain-JSON tests per model or as general 100% extraction accuracy. The initial failures are charged in its timing and retained above.

All three models recovered all 35 table numerical targets once usable output was obtained, including evaluator strata and standard-deviation interpretation. All four printed bar-chart values were recovered. The dual-axis chart differentiated them:

- Qwen3.6 associated all axes/series correctly and recovered every endpoint within the declared tolerance.
- Qwen3-VL associated axes correctly but read the total-reward-without-grounding endpoint as 2.0 rather than approximately 2.3.
- Gemma swapped coordinate and total reward axes and read all four reward endpoints incorrectly.

## Reference audit and limitations

The original WebVoyager reference file contains source-confirmed errors. The source PDF shows Text-only* Overall 44.3 ± 0.6 (rather than 40.3 ± 1.0), WebVoyager* 57.1 ± 0.2 (rather than ±1.1), and GPT-4o* 55.5 (rather than 55.8). The new pilot reference used these source-checked values before inference. Original frozen files were not edited.

After model disagreement, a source reinspection also corrected this pilot's own initial chart annotation: the dashed black Coordinate Reward without Grounding endpoint is about 0.55 on the left axis, not 0.77. The initial annotation had confused it with the solid Total Reward curve. The correction was applied equally to every output, without further model calls. Original references, scores and predictions remain preserved; a hash-bound correction and audited results are separate. This post-output correction and agent-only source annotation limit the independence of these results.

The original first-pass scorer gave a failed request credit for three expected null uncertainty fields; the audited scorer gives every failed request zero field credit. Numerical totals and complete-region rankings were unaffected. The pre-fix run script is preserved with the original manifest; the current script corrects that edge case and cannot silently resume the old code binding.

Results depend on high-resolution crops, source captions, targeted tasks and these four development regions. This does not test blind region discovery, unreadable scans, complete schema publication, retrieval recall, all chart types or unknown-condition abstention. Raw versus normalized scale, statistical intervals and dense curve recovery still need ingestion contracts and checks.

## Recommendation and artifacts

Use **qwen36-27b as the leading candidate for the next ingestion pilot**, with compact output parsed/validated locally and explicit rejection of incomplete output. Keep qwen3-vl-32b as a baseline/fallback. Do not adopt a newer model merely because of parameter count, and do not trust unverified chart values. This experiment does not establish that the current production model must be replaced everywhere.

Machine-readable summary: `docs/results/vlm-quick-v1.json`. Raw inputs, images, frozen first-pass code/protocol, references, responses, correction, audited scores and diagnostic script/results: `artifacts/evaluation/vlm-quick-v1/`. No inference prompts contained scoring references or expected values. No current corpus/index was rebuilt or activated.
