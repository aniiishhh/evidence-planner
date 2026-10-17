# Mixed-evidence repairs and validation

Updated 2026-10-16 on `finish/mixed-evidence-answering`.

## What changed

Mixed answering now calls the existing `UnifiedPlanner` for each text/unit collection and paper partition. It compares three **exact** physical alternatives:

| Route | Work | Useful regime |
| --- | --- | --- |
| P05 | RocksDB postings, build a restricted Flat index, exact search | Selective paper filters |
| P06 | Search the existing global Flat index, filter and expand | Broad or unfiltered searches |
| P08, exhaustive | RocksDB selection and unquantized IVF with every list probed | Other filter/cost crossovers |

Only applicable exact paths compete. Costs are nonnegative fits to measured operator work, calibrated separately on the active text and evidence-unit generations. No answer labels, benchmark category or desired winning route feeds selection. Disjoint paper partitions merge their exact top-k results. A missing calibration is explicitly labeled as an uncalibrated exact fallback. Existing numerical/hybrid/composition/reuse experiments remain available; their historical paths were not deleted merely to make the inventory smaller. Approximate HNSW and partial-probe IVF are excluded from automatic mixed answering.

Equal table values now keep their columns. A new immutable unit generation was built at `data/indexes/evidence-units-text-f1bef0eb141772cf`; the original generation and predictions remain intact. Crop bytes are bound to unit records and checked before vision. Ambiguous unlinked captions are handled more conservatively.

The model chooses from allowed source/excerpt references in a request-specific schema. Shared schema definitions avoid repeatedly expanding the same excerpt enums. Code maps short source handles to canonical IDs, retrieves the exact original quote, rejects unknown IDs and invalid support, and validates source numerical operands. Differences and relative changes execute with decimal arithmetic, with unit checks. A separate model call reviews support, experimental conditions and completeness. One repair is allowed; unresolved failures return an explicit evidence-limited response. This is stronger enforcement than prompt instructions alone, but **model-reviewed support is not guaranteed semantic truth**.

Generic questions can resolve paper names without Table/Figure references. An explicitly named reporting subject takes precedence over a baseline mentioned in the same question. Ordinary words such as “exact” and “step” no longer accidentally resolve to named systems. Generic figure evidence can trigger visual reading without requiring the word “Figure” in the question.

The UI uses a single mixed-answer execution, clears stale result/export state, displays that answer's retrieval decisions, and shows observed timing only for the executed route. Source crops are available; raw transcriptions and operator counters are secondary details. Unsupported structured interpretations fall back to source answering. Typed numerical/composition requests still use their existing database operators.

## Grading and provenance

The previous 85%/95% headline used a permissive grader. It is superseded as a full-answer accuracy claim. Historical JSON reports, including the inconsistent 17/20 versus 19/20 summaries, remain preserved as historical evidence rather than silently edited.

The new full-answer grader requires every requested fact and numerical condition, source-supported citations, no contradictions and the correct refusal contract. Numerical magnitude checks retain K/M scales. Exact answer excerpts are checked while allowing formatting and ordered ellipses. Missing review never counts as success. All requested questions, including failures, count in denominators. Source/reference hashes are verified; resumption binds code, models, inputs, active indexes and calibrations. Existing benchmark construction refuses overwrites.

The PLAN-AND-ACT reference error is corrected through `data/qa/reference-corrections-v3.json`, bound to the original reference hash. The 48.15% Table 3 backbone is QWQ-32B. Original frozen references remain unchanged.

## Measurements

- **Physical retrieval:** 16 disjoint validation probes across the two indexes selected P05 eight times, P06 four times and exhaustive P08 four times. All three alternatives returned identical neighbors for every probe. This validates exact physical retrieval, not semantic relevance or source-answer accuracy. [Saved checks](mixed-planner-v3.json).
- **Adversarial grading:** six deliberately incorrect answers with real source IDs were rejected: swapped conditions, wrong scales, nonsense semantic content, omitted hybrid explanations, refusal with target numbers, and invented energy measurements with a disclaimer. [Results](mixed-adversarial-v3.2.json).
- **Historical v2 rescore:** 13/20 outputs were accepted under the stricter automatic review. This is **not a replacement independently established accuracy**: two chart answers lack saved visual-reading evidence in the old prediction rows, some long review excerpts fail mechanical excerpt checks, and the refusal flag is part of the new contract. The original VRL-Bench answer's 39% versus 45% error is source-confirmed. [Rescore](mixed-evidence-v3-source-qa-v2-audited.json).

**Complete generic development run: 6/8 accepted (75%)**, zero request failures. AWM, MolmoWebMix, ContractSkill, QueryGate, VRL-Bench and DOM-Q-NET passed. SGV and the electricity refusal failed the full-answer checks. [Bound eight-case report](mixed-evidence-v3-source-qa-generic-v3-final-bounded.json).

These failures exposed a reviewer-interface ambiguity: internal calculation offsets were mistaken for measured operands. The reviewer now receives resolved typed quantities and computed results. Refusal instructions also require a small relevant set of supported citations instead of the whole evidence inventory. A separately bound two-case recheck is reported below; it does not replace the eight-case run or establish a new full-run accuracy.

The eight-question generic set is a **development regression authored after v2 review**, using known source references. It is not a fresh held-out benchmark and is never described as one. No paper IDs or Table/Figure locations are supplied to its inference calls.

**Targeted post-repair check: 1/2 accepted.** The electricity question now gives a source-bounded refusal and passes. SGV still refuses: generated arithmetic orientation contradicts the prose (accuracy increase versus negative difference, and bias reduction versus positive change). The support check catches that conflict and suppresses the draft. This is an unresolved synthesis limitation, not a retrieval miss or an accepted wrong measurement. [Two-case report](mixed-evidence-v3-source-qa-generic-v3-targeted-final.json). Do not merge this subset into the preceding run as a newly measured 7/8 score.

**Local checks:** all 152 tests passed; Ruff, JavaScript syntax and whitespace checks passed. The final diagnostic cleanup also clears earlier repair errors after an answer is accepted; saved evaluations predate that cleanup and the subsequent reviewer error-field bounds described below.

## Attempts retained

- Freehand literal quote copying caused paraphrased or reconstructed rows to fail provenance checks.
- Unlabelled numeric excerpt offsets were miscounted; explicit indexed excerpts improved the interface to the model.
- Freehand long source IDs still caused shortened or invented IDs. The current schema constrains allowed source/excerpt pairs and maps short handles back in code, including validated grouped/range citations. Arithmetic uses typed source operands rather than ambiguous array offsets.
- Early larger-model requests timed out. The Voyager catalog and official API documentation were checked: Qwen3.5 supports native structured output and an explicit `reasoning_effort=none`. The provider now sets that mode for Qwen3.5, and a structured smoke request returned successfully in about one second. Current synthesis/support review use `qwen35-122b-a10b`; grading uses a separate `qwen36-35b-a3b` call. Review remains model-assisted, not independent human annotation.
- Freehand grading excerpts sometimes quoted the source rather than the candidate. The current grader selects actual candidate answer lines and materializes its excerpts in code.
- Invalid numeric strings and ranges caused structured-output failures; numerical values now have a numeric-literal schema constraint. A numerical finding's literal excerpt satisfies provenance without a duplicate support entry.
- Development predictions and preliminary reports remain under distinct output prefixes. Preliminary summaries are archived in `artifacts/evaluation/v3/development-history/`, with original raw predictions preserved. Truncated reviewer output gets one larger-budget retry; incomplete outputs are never accepted as complete answers.

## Live UI check

A broader MolmoWebMix paraphrase exposed a reviewer returning its reasoning draft inside `issues`, exhausting the token budget even though the prompt requested short failures. Native schema bounds now limit this array to four entries of at most 240 characters each. These output bounds preserve the support/completeness decision and refusal checks; they do not silently accept truncated reviews. The frozen eight-case and targeted scores above are preserved and have not been recomputed for this final robustness change.

The live request completed and the UI displayed the current trace, route estimates/observations and source crop. Both global collections chose P06; displayed local search observations were 0.417 ms for units and 1.55 ms for text, with 6.2 ms retrieval and 69.6 s overall. This is a single UI check, not a latency benchmark; earlier calls were cached.

**Known accepted semantic error:** this live answer reported 2.6K domains and added “(tasks).” The cited crop's column is **Domains**; it does not establish the requested task count. The separate support model accepted the draft. This is a concrete remaining verification failure, alongside the conservative SGV refusal, and prevents a claim that answer reliability is finished. Evidence is preserved in `artifacts/evaluation/v3/live-ui-check.json`. The source crop and planner view were visually inspected; the planner screenshot is `artifacts/delivery/mixed-planner-ui.jpg`.

## Limits

Exact vector neighbors do not guarantee relevant evidence, correct PDF extraction, correct conditions or complete source coverage. Chart interpretation remains a vision-model reading. Support review and grading can make mistakes and introduce conservative refusals. Selective questions about a named paper naturally favor P05: all 16 retrieval decisions in the eight-case generic run selected it. The independent physical probes demonstrate genuine cost crossovers; the QA run does not demonstrate balanced route use. Route diversity is workload-dependent, never forced. End-to-end latency includes model calls; local route calibration is not evidence of an end-to-end QA speedup. No forced round-robin, fabricated winner balance or answer-reference access occurs in inference.

## Reproduction

Use the active descriptors in `artifacts/semantic-corpus.json` and `artifacts/evidence-units-corpus.json`. Run `scripts/calibrate_mixed_retrieval.py` only when creating calibration for an uncalibrated generation; existing calibration files are immutable. The script guide documents strict evaluation and saved-output rescore commands. All saved inputs and reports are included in the refreshed delivery manifest; credentials remain outside it.


The current Voyager configuration was checked against [Chat Completions documentation](https://docs.rc.asu.edu/ai/api/chat) and the account's live `/v1/models` catalog. The selected Qwen3.5 model advertises native schema support and a 262,144-token context. The model name and reasoning setting are explicit; no gateway `auto` router is used.
