# Final paired scientific charts

All three frozen adapters ran on the same eight original evaluation figures: Qwen3-VL32B, Gemma4-31B and local pinned DePlot. Seven are simple bar/line charts; WebRouter is a separately identified boxplot. Extraction sees only the original crop; the common language reasoner receives the question and extracted table. Source references never enter either prompt.

| Adapter | Selected requested value(s) | Complete question | Truncated transcription |
| --- | ---: | ---: | ---: |
| Qwen3-VL32B | 3/8 | 1/8 | 3/8 |
| Gemma4-31B | 4/8 | 3/8 | 3/8 |
| DePlot | 2/8 | 2/8 | 1/8 |

Selected-value scoring requires target identity and the original reading tolerance. Complete-question scoring additionally checks requested comparisons, conditional labels and erroneous premises. A truncated full-table output can still contain the requested value; its incomplete status is retained. These are selected-target results, not exhaustive chart-cell extraction accuracy or a general model ranking. With only eight curated figures, differences are descriptive.

Important retained failures:

- All methods output the attacked distribution's13–15 peak bin, but the vision tables distort success/failure components; DePlot loses the OSWorld panel attribution. None fully compares the attacked and unattacked distributions.
- Qwen obtains Synapse's73.1-point drop but misassigns its first/second settings, so the full question fails.
- Gemma transcribes WebRouter's correct62.7 median, but the common reasoner picks65.9, the wrong annotation. Better transcription does not guarantee correct downstream selection.
- Gemma and DePlot recover WALT's maximum5 attempts, while full workflow labels remain unreliable. This does not validate all bars/categories.
- Qwen's45 endpoint misses the source 45.3±0.2 reading tolerance; Gemma and DePlot recover the endpoints within tolerance.
- No method recovers both response-length endpoints with their distinct correct Step coordinates.
- No answer corrects the frozen blue4B/orange-cache premise: the original chart actually uses a blue8B cascade and orange4B cascade. Gemma has a nearby8B41 value in transcription but answers38 to the wrong premise.

Settings are unchanged from the four-figure development comparison: full-table512-token adapters and a shared300-token question reasoner. The limitations of that bounded adapter were deliberately retained through evaluation rather than improving the prompt using test outputs. DePlot runs in a separate process from FAISS to avoid the previously observed OpenMP collision. API replay flags and original times remain separate from current client latency.

The [per-case review](scientific-chart-final-v1.json) retains transcriptions, answers, failure notes and timing provenance. Codex reviewed them against previously published source/PDF annotations and tolerances; there is no independent human adjudication. These offline chart adapters are evaluated components, not a claim that the live numerical planner handles arbitrary chart questions. No result is silently promoted to an exact database measurement.
