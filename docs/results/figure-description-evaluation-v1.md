# Frozen scientific figure-description check

The development-frozen Qwen `qwen3-vl-32b` classifier attempted all eight requested evaluation images, with the same prompt/schema, temperature zero and Voyager gateway add-ons disabled. Seven responses validated against the output contract; one failed. Valid output is not evidence of a correct classification or numerical reading.

The valid responses contain three `simple_bar` and four `simple_line` labels. Independent structural inspection of the original crop had identified the WebRouter figure as a box plot; the classifier called it `simple_bar`. That error remains unchanged. The WALT attempts-per-workflow figure failed because the completion reached its 1,000-token limit. A cache-only diagnostic confirmed `finish_reason=length`; it made no new network requests and did not replace or repair the response.

The exact selection, input hashes, prompt/implementation hashes, model outputs and failure are in [the run record](figure-descriptions-evaluation-v1.json). The separate [failure diagnostic](figure-descriptions-evaluation-diagnostic-v1.json) preserves the original outcome. The classifier was not retuned using these evaluation results.

This is a bounded figure-description check, not the final scientific chart QA evaluation. Numerical source references, extraction accuracy, missed-figure detection, answer quality and optional human review remain separate work. Current source-QA reference answers are still pending.
