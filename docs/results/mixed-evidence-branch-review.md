# Review of `finish/mixed-evidence-answering`

Reviewed 2026-10-16 at commit `655ba63`, relative to `main` / cleanup commit `028fe54`.

## Verdict

Keep the evidence-indexing and retrieval work. It is a real, useful improvement in source access. The branch does **not** establish reliable 95% general question-answering accuracy or improved cost-based planning. Its grader admits demonstrably incorrect answers, its benchmark provides explicit source locations, and its new answer path fixes the physical plan to P05.

I found no evidence that the 20 v2 answer texts were fabricated or copied from the scoring references. That conclusion is limited to the implementation and local artifacts inspected; it is not an independent audit of the model provider or an exhaustive correctness review.

## What is genuine

- The workspace was already on the requested branch and clean when review began.
- The new unit index contains 1,751 source-derived records: 916 detected tables and 835 detected pictures across 100 papers. The pipeline uses existing Docling extractions, original PDF region text, actual vector indexes and RocksDB metadata infrastructure.
- The new answerer combines text and table/figure retrieval, optional question-aware vision, and Voyager synthesis. This addresses a genuine limitation of the previous text-only retrieval.
- All 20 saved v2 answer strings and their `insufficient` flags match cached `qwen36-35b-a3b` Voyager responses. I found one matching synthesis cache record per question among the cache files created since the local freeze-manifest modification time.
- All 265 evidence items supplied in those cached requests match their current index records on the source fields present: content/body, paper ID, caption, printed label and page. Their system prompts match `SYNTHESIS_PROMPT`; user payloads contain `question` and `evidence`. No scoring-reference payload was found in that path.
- The eight v2 question papers do not overlap the 30 papers used by v1 questions. They are part of the searchable corpus, as expected for retrieval; corpus inclusion is not itself answer leakage.
- The four current v2 freeze hashes match their files. Local modification times are consistent with freezing before the saved requests, though timestamps and a status string do not independently prove an immutable evaluation history.
- The six new tests pass locally: `.venv/bin/python -m pytest -q tests/test_mixed_evidence_answering.py` → `6 passed`.

## Findings

### P1 — The grader does not measure full answer correctness

Location: `scripts/evaluate_mixed_answering.py:54–148`.

Numerical grading looks for target numbers anywhere in prose. It ignores their assigned method, configuration, unit and requested semantic explanation. Thousands/millions suffixes are stripped without scaling. Semantic grading matches any of the first three words of each required fact and needs only half the facts. Citation presence is recorded but not required for success; expected source labels are collected but unused. A refusal keyword anywhere can pass an unanswerable question even alongside a fabricated answer.

These offline probes against the actual v2 references all received `target_correct=true`, with **no citations**:

| Question | Deliberately bad answer | Why it is wrong |
| --- | --- | --- |
| qa-v2-006 | `Without SGV: Acc 80, Bias 12. With SGV: Acc 68, Bias 27.` | Reverses the two configurations. |
| qa-v2-003 | `278.5 trajectories, 2.2 steps, mixture ratio 0.80.` | Omits the required thousand/million scales. |
| qa-v2-010 | `NOT_FOUND is my favorite breakfast.` | Does not explain either error code. |
| qa-v2-012 | `33.4 36.7` | Omits the requested offline/hybrid mechanism explanation. |
| qa-v2-004 | `I cannot establish anything. Random numbers: 59.0, 3.91.` with `insufficient=true` | Refuses the answer and identifies no winning method. |
| qa-v2-018 | `AWM consumes exactly 7 kWh per episode. Carbon intensity is not reported.` | Invents the requested energy measurement. |

This is not merely a theoretical weakness: saved v1 success `qa-evaluation-022` gives WebRouter's 82.3% / $0.12 and a table citation but omits the explicitly requested router-method evidence. The new grader credits it anyway. Baseline v1 reporting evaluated complete requirements, including method evidence; its 15/40 and 13/40 cannot be compared directly with the new 34/40 without a common grading protocol.

Recommendation: grade numerical facts as value/unit/condition/source tuples, require the requested semantic facts and valid supporting citations, and check refusal contradictions. Regrade saved outputs before running more inference. Report partial number recovery separately from complete-answer accuracy.

### P1 — New answer generation does not use cost-based route selection

Location: `src/evidence_planner/answering.py:248–268,379–403`.

Both vector searches explicitly call `plan="P05", mode="exact"`. Explicit labels are resolved through an in-memory lookup; eligible records are selected by scanning the loaded record lists. No candidate enumeration, calibrated cost comparison or planner-selected alternative occurs in this answer path. Numerical comparisons and differences are produced by the LLM, without typed deterministic arithmetic execution or verification.

The existing database planner remains separate and is not invalidated by this finding. However, the new benchmark demonstrates retrieval/synthesis coverage, not sophisticated planning or planner speedups. Building HNSW/IVF files does not demonstrate selecting or executing those alternatives here.

Recommendation: preserve this as a retrieval/synthesis component, integrate it with the typed planner, and return the actual selected operators and cost trace for the answer. Use deterministic operators for applicable numerical comparisons.

### P1 — Table serialization destroys legitimate cells

Location: `src/evidence_planner/evidence_units.py:50–68`; the current `test_serialize_grid` expects this destructive behavior.

The serializer removes adjacent identical text without checking whether cells actually share a span. Equal measurements in distinct columns therefore disappear and subsequent columns shift.

Concrete source-backed example: VRL-Bench Table 1 has this Retry SR@6 row:

```text
87.3 | 82.5 | 82.5 | 45.0 | 39.0 | 50.0
```

The indexed Docling-grid representation becomes:

```text
87.3 | 82.5 | 45.0 | 39.0 | 50.0
```

The cached `qa-v2-015` answer reports DeepSeek-V4 Flash WebShop Retry as **39.0%**, while the original PDF and crop show **45.0%**. The column shift is a plausible contributor, not a proven exclusive cause: the same evidence packet also contains correct original PDF words. This question is correctly recorded as failed by the current grader.

Recommendation: preserve column positions and use actual span metadata for merged cells; repair the regression expectation and build a new immutable unit generation.

### P1 — “Verified citations” and exactness claims exceed enforcement

Location: `src/evidence_planner/answering.py:389–416`; `src/evidence_planner/web/app.js:1268,1281`.

The answerer removes unknown IDs from the returned `source_ids` array but leaves invented citations in answer prose. It allows substantive, non-refusal answers with zero valid citations. It does not check whether cited evidence supports the claim, value or condition. Prompt rules alone do not enforce these properties.

An offline stub supplied an actual evidence item saying score 12 and a model output saying `The score is 999 [invented-source].` The answerer returned that text unchanged, `source_ids=[]`, `insufficient=false`, and the qualification “Grounded answer ... with checked source IDs.”

Recommendation: reject or repair invalid citations, require support for substantive claims, validate numerical findings against the source contract, and distinguish ID validation from entailment in UI wording.

### P2 — Fresh benchmark narrows the user-facing task substantially

Locations: `data/qa/source-qa-v2/questions.json`; `scripts/evaluate_mixed_answering.py:195`; `src/evidence_planner/answering.py:233–244,273–287`.

Nineteen of twenty v2 questions name a Table/Figure number, and every question supplies paper IDs directly to inference. Exact label lookup can select the intended unit before vector retrieval. This is legitimate for a source-located benchmark, but it does not validate the requested generic natural-language experience or paper resolution. Both chart questions use the same DOM-Q-NET Figure 3 and ask qualitative legend/axis questions; they do not establish reliable numerical chart extraction across figures.

Vision is triggered by figure-related words in the question, so generic questions whose relevant evidence happens to be a figure may not receive a visual read.

Recommendation: retain and label this benchmark as source-located validation. Add a small separately frozen set of generic paraphrases without supplied paper IDs or Table/Figure references. Select cases by declared workload strata, retaining failures.

### P2 — Reproducibility and UI trace boundaries need repair

- `docs/results/mixed-evidence-source-qa-v2-all.json` reports **17/20 (85%)**, while `mixed-evidence-benchmark-v2.json` and the current raw stored scores report **19/20 (95%)**. Recomputing scores with the current scorer also gives 19/20. The published detailed rows equal the raw rows. Thus there is a stale/inconsistent summary, not evidence here of invented answer text. The reason for the score transition is undocumented.
- The builder overwrites benchmark files and assigns `frozen_before_predictions`; the evaluator does not verify those hashes. Resumption trusts question IDs alone. Failed requests are excluded from the accuracy denominator; that does not change this particular v2 run, whose 20 requests completed, but can bias future runs.
- `runMixedAnswer` / `renderMixedAnswer` update the answer and evidence without resetting the previous `state.result`, planner panels or export state. The plan shortcut still opens the planner tab. After an earlier planned query, a mixed answer can therefore coexist with a stale planner trace. The ordinary semantic flow also makes a separate `/api/answer` request before `/api/run`; the later planner trace is not the route that generated the synthesis.
- New evidence packets omit `crop` from their unit items, although `renderMixedAnswer` requires `item.crop` to show the crop image. The new crop-serving endpoint alone does not complete that UI path.

Recommendation: derive reports from one versioned scoring run; bind inputs, code, models and settings on resume; count all requested cases. Clear unrelated UI traces and distinguish separate requests. Include crop metadata in evidence responses.

## An inherited reference error discovered during review

`data/qa/source-qa-v1/scoring/answer-references.json`, `qa-evaluation-026`, labels the 48.15% PLAN-AND-ACT Table 3 result as Llama-3.3-70B. The actual source crop shows **QWQ-32B**. The new saved answer correctly identifies QWQ-32B, though it still omits the separately requested planner/executor method citation.

The source crop was visually inspected at:
`data/extracted/2503.09572v3/ad08b2478a007327/table-2-page9-0.png`.
VRL-Bench's source crop was also visually inspected at:
`data/extracted/2609.12404v1/4f37a466031d8f4f/table-0-page5-0.png`.

This inherited label error must be corrected explicitly under a new reference/scoring version. Do not rewrite historical outputs or assume the previous reference set is infallible.

## Recommended next work

1. Preserve this branch's outputs and label the current percentages as results under a permissive automatic grader.
2. Fix table serialization, citation enforcement and misleading UI traces; retain the useful unit indexing.
3. Correct known reference errors and apply a stricter, shared scorer to existing predictions. No new broad inference run is needed for that step.
4. Connect mixed retrieval to actual planner decisions and typed arithmetic, then verify a small generic-question set and its real execution traces.

I did not calculate a replacement full-answer accuracy: the source review was targeted, not an exhaustive independent annotation of all answers.

## Review scope

Read the branch diff, answerer/index builder, evaluation code, benchmark inputs, reports, saved predictions and matching v2 Voyager request/response cache records. Ran the six new tests and offline adversarial scorer/citation probes. Inspected the two original source crops above and VRL-Bench PDF text. No new model calls, broad evaluation, server restart, implementation edits or changes to historical measurements were performed. Only this review document was added.
