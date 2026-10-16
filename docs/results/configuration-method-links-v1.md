# Configuration-to-method source links

The automatic corpus now has a published semantic policy for all **568 configurations**. Each accepted decision is backed by literal source sentences and a checked subject-attribution route. A row naming a baseline does not inherit the reporting paper's architecture. Cross-paper source links are allowed when the actual named method has evidence in its own paper or an explicitly named passage; numerical comparison scopes remain unchanged.

The frozen policy asks whether the method has separately invoked subpolicies or a planner delegating to a distinct executor/controller. Ordinary chain of thought, a model backbone, training or tool use alone do not establish it. Negative decisions require explicit contradictory evidence; lack of description is unknown. Altered/replicated/composite variants need their own literal variant evidence.

## Method and development

The pipeline uses printed configuration metadata and the immutable 18,153-chunk source index, without reading QA questions, scoring annotations or references. Unique short title prefixes supply candidate origin identities. Other named methods retrieve exact literal-name mentions. Generic backbones, humans and unresolved generic labels remain unknown. A fixed architecture probe is genuinely embedded with the index's Qwen embedding model; exact FAISS P05 retrieves four passages, plus at most two explicit own-method introductions.

A 24-configuration development sample used only development-paper text, selected structurally as sixteen title-origin candidates and eight other cases. Accepted positives for SteP and AdaPlanner were checked against the supplied original passages. A text-only Agent-E variant remained unknown when only a family-level quote was available. This is agent/model review, not independent human accuracy.

The first development attempt copied/paraphrased quotes and encountered incomplete structured responses; fifteen staged outputs were preserved before stopping. A second sentence-reference attempt encountered an output-schema failure before the final boolean field; twenty-one outputs remain preserved. A separate development probe showed enum strings completed with both tested models. The final pipeline uses source sentence IDs and an enum support field, without repairing partial JSON. The final 24-case development run had three positives, twenty-one unknowns and one inference/validation failure. The [protocol](../evaluation/configuration-links-protocol-v1.json), input/model/prompt and implementation hashes were frozen before full-corpus publication.

For each positive/negative result, code reconstructs a consecutive literal span from selected sentence IDs, rather than asking the model to rewrite a quote. The quote must name the subject, or an independently selected introduction must establish the source paper's own method. The latter cannot license a different reporting-paper baseline. These guards establish provenance and reject obvious subject drift; they do not prove semantic truth.

## Publication and coverage

| Outcome | Configurations |
| --- | ---: |
| Positive | 35 |
| Negative | 13 |
| Unknown | 520 |
| No eligible named-agent candidate text | 235 |
| Attempted model classification | 333 |
| Validated model response | 320 |
| Inference/validation failure, retained as unknown | 13 |
| Supported links using a different source paper than the reporter | 29 |

These rows overlap where indicated: failures and no-candidate cases are subsets of unknowns. The high unknown count limits coverage. It includes ungrounded backbones, replications, missing method descriptions and failures; it must not be interpreted as evidence that those methods lack the capability. The durable [JSON summary](configuration-method-links-v1.json) retains rule-specific downgrade counts. No full-corpus model/prompt changes were made after the freeze.

The policy generation is `24223af8bc0472c2`. Its semantic identity excludes timing/replay flags and includes decisions, exact source passages, configuration hashes, model/request identity and implementation/data bindings. Repeating publication reproduced the same generation. Runtime checks the corpus/text generations, code, policy/manifest/source hashes and literal positive/negative evidence, then attaches predicates only if configuration content matches. The source corpus and previously completed physical-study implementations remain unchanged.

## Execution and interface

A separately rebuilt mirror index passed **11,168 independent SQLite/physical-plan checks** across **2,792 requests and 349 source groups**. Both score directions, observation/configuration-distinct output, machine/all populations and all P09/P10 × nested-loop/hash alternatives agree. There are 61 nonempty machine/distinct/highest-first source queries. This validates execution against frozen model decisions, not extraction or semantic accuracy.

In the automatic SteP success group, both SteP and AdaPlanner have source-backed positive decisions. The semijoin returns their stored printed-scale values 0.96 and 0.93; other unresolved baselines remain excluded. This is a within-source ranking, not a claim that those are the only methods that truly use decomposed control. The API compares all four hybrid alternatives and retains source-quote provenance with results. A collapsed Method evidence section shows the relevant quote and its actual source paper. Natural language can explicitly request the automatic extraction and choose a source group without writing internal IDs.

## Reproduction

```sh
uv run python scripts/link_configuration_text.py development --limit 24
uv run python scripts/link_configuration_text.py publish
uv run python scripts/verify_automatic_hybrid.py
uv run evidence serve --warm-ann
```

The development command is a recorded pre-freeze step, not a direction to retune a completed policy. Publication resumes source/model caches and checks the frozen binding. It does not need another writable handle on the live numerical index; the server attaches on restart. SQL verification builds a separate mirror. Raw attempted development reports and provider responses are retained under `artifacts/` and `data/cache/`. Final source-QA, independent reference annotation and paired baseline evaluation remain separate required work.
