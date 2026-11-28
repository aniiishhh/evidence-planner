# CSE 510 technical report

`main.tex` is the editable IEEE conference source. Upload `main.tex` and its three figure PDFs to Overleaf and use pdfLaTeX, or run `latexmk -pdf main.tex` from this directory with IEEEtran installed. The compiled draft is `technical-report.pdf`.

The Workload Assignment follows slide 12 of the final presentation. Incorporate any presentation feedback the instructor sent to the group.

## Reproduce the reported scores

Start in the project root with a copy of this folder. The archive restores the v1 and v2 predictions, grading records, and cached operation vectors, plus the v2 route replay. The following commands rebuild the answer and replay summary from recorded inputs without issuing new model calls.

```sh
uv sync --locked
tar -xzf final-report/saved-results.tar.gz
uv run python scripts/evaluate_final_demo.py report --version v2
uv run python scripts/report_final_demo.py --version v2
cmp docs/results/final-demo-routes-v2.json artifacts/revamp/final-demo-v1/route-replay-v2/report.json
uv run --with pytest python final-report/check_coverage.py
```

The workflow diagram follows slide 4 of the presentation. The answer-quality chart uses [the v2 saved judgments](../docs/results/final-demo-v2.json). The scaling chart uses all four sizes in [the earlier planner study](../docs/results/planner-evaluation-v1.json). Regenerate the figures from the project root.

```sh
uv run --no-project --with matplotlib==3.10.7 python final-report/plot_report_figures.py
uv run --no-project --with matplotlib==3.10.7 python final-report/plot_scaling.py
```

The coverage check varies only the status passed to the production executor. The accepted-status arm simulates an unflagged extraction problem.

## Restore data for a live replay

The saved-results archive supports aggregation and inspection. A live dashboard or new route timing also needs the original PDFs at `data/corpus/papers/`, source views at `data/revamp/corpus-v1/source-views/`, the data generation named in `data/revamp/corpus-v1/searchable.json`, and the native indexes under `data/revamp/native-index/`. For the final cost-model binding, restore the model, contract, and activation files named in `artifacts/revamp/final-demo-v1/physical-contract.json` and use the Python, NumPy, FAISS, and thread settings in that contract. See the [project restore guide](../docs/replay-and-rebuild.md) for the live commands. The saved timings can be examined on a different machine. New timings should record that machine's setup.

Keep credentials in a local `.env` based on `.env.example` when running live inference. For the full artifacts submission, provide the grader with the live data through a course-accessible package or download.
