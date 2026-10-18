# Five-minute pilot demo

Start `uv run evidence serve` and open [the dashboard](http://127.0.0.1:8765/). The active dataset is **15 real papers**, with separate fictional scale datasets. User input is natural language; no table IDs are needed.

1. Ask **“What latency does WebSight report for its own 7B model on the Showdown/Clicks benchmark?”** Evidence shows the selected source cells, configuration and units. The engine selects the source before executing a typed lookup.
2. Open **Planner**. Numerical alternatives are N_SCAN (source scan), N_POST (column postings) and N_ORDER (decimal covering index). Only eligible alternatives compete by estimated cost. Observed alternative timings appear only if measurement was requested; a prediction is not a measurement.
3. Ask **“What is the total cost across the four construction stages listed in AutoWebWorld's stage-cost breakdown?”** The database computes **447.37 USD** using source decimals; an LLM does not do the arithmetic.
4. Ask **“On which ToolQA categories does BAGEL perform worse than zero-shot despite a higher overall average?”** This uses qualitative chart relationships, exact FAISS retrieval and RocksDB source links. Chart relationships do not establish unprinted coordinates.
5. Ask **“How does ShowUI select useful visual tokens from a screenshot rather than treating every patch equally?”** Show the actual passage/figure evidence and checked source spans. Prose is a reviewed model candidate, with unsupported claims withheld.
6. Ask **“Within AgentOccam's main WebArena ablation, which configurations include planning actions, and how do their overall success rates compare?”** The source-owned capability executes as a membership semijoin; unknown configurations stay unknown. The final-stage stored value is **43.1 percent**.
7. Explain the measured planner result: **17/19** bounded development probes selected a route no more than 20% slower than the fastest observed eligible alternative. This is a warm operator study, not an answer-accuracy score or total request speedup. The 1K mock has substantial prediction errors.

For scale exploration, start another server with `uv run evidence serve --port 8766 --descriptor data/revamp/mock-attributes-5101/50000/searchable.json`. Its **50K measurements**, 231,300 records and 10,200 genuine vectors describe fictional studies. Do not present their answers as real research results.

Identical questions may reuse cached model responses; database execution still runs. Route choices depend on query/data costs, with no artificial rotation. Unsupported populations and unprinted chart coordinates require an explicit limitation. See [current results](final-report.md) for the complete-run failures and separate targeted repairs.
