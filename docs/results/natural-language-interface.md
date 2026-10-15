# Natural-language interface checkpoint

October 15, 2026. The user requested a simpler input surface while retaining detailed planner explanations. The default view now has one question box, exactly three visible example questions, category buttons and an expandable list of additional examples. All technical dropdowns are inside collapsed advanced controls. No query runs merely because the page loads.

An answer summary appears before the pipeline, predicted/observed costs, work counters, score-distribution plot, citations/crops and raw typed query. Successful natural-language execution focuses the answer and scrolls it into view, respecting reduced motion. An Edit question link returns to the input.

## Actual execution and validation

`POST /api/interpret` uses a bounded parser for simple language and a schema-validated Voyager proposal for richer wording. It returns a typed numerical, semantic or hybrid request, or a clarification. `/api/run` uses the same common cost planner and executors as the structured interface. No example bypasses interpretation through a hidden canned execution result.

The original twelve example questions were submitted to the real interpretation endpoint and returned valid typed requests. Live browser executions passed for:

- A WebArena-paper numerical query, with a source-local answer and four numerical paths.
- A paper-topic search over real embedded chunks, selecting P06.
- A rare-bottom hierarchical/vision hybrid query, selecting P09 and returning three qualifying configurations when five were requested.
- A missing-study question, followed by one clicked study choice and actual execution.
- Exactly three examples, category browsing, and the expanded additional-example list.
- A 390-pixel mobile viewport, with zero visible dropdowns initially and no horizontal overflow before or after execution. Successful execution focused `answer-title`.

Free-form wording was also tested against the real language service. “Could you provide an ordered list of the three highest success values from the WebArena paper?” produced a validated numerical request, then executed successfully using P04. A polite variation about four vision configurations in the rare-bottom mock study compiles locally and executes using P02.

An initial model proposal wrongly added a hierarchical condition to an ordinary numerical question. This was caught during implementation. Code now refuses an unrequested hybrid condition, and a regression test checks the refusal. Explicit result limits, directions, known scopes, measurements and supported metadata anchors constrain model proposals. Multiple measurements/populations and unsupported capability ranking are not silently reduced to a different question. Ambiguous studies use plain-language choice labels. Corpus choices now include source headers, context axes and pages. Model prompts contain only the explicitly selected scope or named paper, with a 24-group bound, rather than the full corpus of reporting groups. Two additional MIN/MAX examples execute ordered proof paths and expose their source witnesses; see [current corpus and extrema results](corpus-and-extrema.md).

49 pytest tests pass, including real HTTP interpretation-to-execution, invalid scope choices, model-added/dropped conditions and source metadata. Ruff and JavaScript syntax checks pass. Browser screenshots are ignored local artifacts under `output/playwright/natural-*.png`.

## Limits

This is a bounded language interface, not proof of arbitrary language understanding. Source-claim ranking and configuration-level hybrid ranking have explicit result units. Rich model proposals can still misunderstand wording beyond checked anchors; the applied interpretation and typed query remain inspectable. Semantic responses show retrieved passages rather than claiming a verified synthesized scientific answer. Numerical ranking by capabilities without a supported frozen policy is explained as unavailable. Broader source linking, capability policies and final held-out/source-QA evaluation remain active project work.

Interpretation and embedding request time are separate from planner/executor time. Provider cache replay is distinct from fresh model inference. Credentials remain server-side.
