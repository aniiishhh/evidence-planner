# Scientific chart development comparison

Four original scientific-paper crops and twelve paired transcriptions/answers were run with Qwen3-VL32B, Gemma4-31B-IT and pinned local DePlot. Transcription saw only the source image; the same qwen36-35b-a3b reasoner then saw the extracted table and frozen question. Scoring references, expected values, question IDs and categories stayed out of model inputs. The protocol binds adapter/provider/runner hashes and the unchanged question/region selections. These are development diagnostics, not held-out findings or a general model ranking.

| Method | Requested numerical target supported | Strict source-value QA | Approximate-wording QA sensitivity |
| --- | --- | --- | --- |
| Qwen3-VL32B |1/4|1/4|1/4|
| Gemma4-31B-IT |2/4|2/4|2/4|
| DePlot |1/4|0/4|1/4|

The target metric includes series/category/axis identity, not just a nearby number. Strict QA uses printed decimals exactly and declared reading tolerances for visual estimates. The separate approximate-wording sensitivity allows0.5 axis units for the BAGEL question, which explicitly asks approximate values; this does not turn DePlot’s rounded41.0/43.0 into correct 40.9/43.3 source transcription. This sensitivity is development analysis, not a frozen final scoring rule. All failures and unknowns stay in the denominator. Codex grades the saved outputs against its original-source annotations; this is not independent human evaluation.

WebChallenger’s printed 51.0/48.6 comparison survives all three transcriptions, but the shared reasoner reverses the winner for DePlot’s table. The dual-axis grounding chart yields a wrong 2.5 reading, a truncated Gemma table and corrupted DePlot step labels. Both vision models assign ToolQA’s 40.9/43.3 Average labels to Yelp and then abstain. The WebSight crop exposes a misspelling in the frozen question; its bar is Browserable, about 90%, and the original numerical reference is unchanged after reinspection.

The first attempt terminated when a shared publication helper imported FAISS into the same process as PyTorch, causing an OpenMP runtime conflict. Attempt 1’s partial output, protocol and failure note remain. Version2 uses a standard-library atomic writer and completed all twelve attempts without an unsafe runtime override. Model replay flags and original request times are retained separately from local DePlot load/per-image times; cached provider timings are not newly measured live calls. Durable per-case transcriptions, answers, grading reasons and timing provenance are in `scientific-chart-development-v2.json`.

These results motivate a bounded, panel/axis-aware chart adapter and validated code arithmetic before final evaluation. They do not establish that the existing description stage answers numerical chart questions. No evaluation-split chart predictions have run.
