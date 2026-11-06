# Script guide

The current answer-quality workload is the frozen **80-question final demo**: 30 numerical, 25 chart, and 25 semantic questions. The latest v2 grounded-engine result is **71/80 complete**. Read [the v2 report](../docs/results/final-demo-v2.md) and [the delivery plan](../docs/final-delivery-plan.md) before running an evaluation command.

Run commands from the repository root with `uv run python scripts/<name>.py`. Saved reports can be read without making model calls. Evaluation runs make provider calls; route replay runs measure database alternatives locally. Do not overwrite a frozen artifact when investigating changed code or data: pass a new `--output-dir` to create a separate, versioned run.

## Final demo commands

The v2 evaluation artifacts live at `artifacts/revamp/final-demo-v1/evaluation-v2/`; the offline route replay lives at `artifacts/revamp/final-demo-v1/route-replay-v2/`.

| Command | Purpose |
| --- | --- |
| `uv run python scripts/evaluate_final_demo.py report --version v2` | Summarize saved v2 predictions and judgments into `docs/results/final-demo-v2.json`; no inference. |
| `uv run python scripts/report_final_demo.py --version v2` | Render the Markdown report from saved result and route-replay artifacts; no inference. |
| `uv run python scripts/replay_final_demo_routes.py --version v2` | Measure eligible physical alternatives for the captured operations. This is a new local timing replay, not answer generation. |
| `uv run python scripts/evaluate_final_demo.py run --version v2 --engine-only --reuse-text-from artifacts/revamp/final-demo-v1/evaluation-v1` | Run fresh engine answers while reusing the validated text baseline. This makes model calls; the saved v2 evaluation is already complete. |

The evaluator also has `freeze` and `report` phases. `freeze` records the frozen workload and code/data bindings before a new evaluation. For a changed implementation, use a distinct `--output-dir` for both `freeze` and `run`; the evaluator rejects changed bindings in an existing output directory. Its version selector is `v1` or `v2`, so the output directory is the isolation point for another run of the same evaluator version.

## Other preserved entry points

The repository retains ingestion, mock generation, verification, and earlier experiment scripts for reproducibility. These can download data, publish database generations, or make inference calls. Consult the script source and the relevant historical artifact before using them. They do not define the current 80-question result.
