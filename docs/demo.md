# Five-minute demo

Open the dashboard after restoring the saved local data; setup is in the [run and restore guide](replay-and-rebuild.md). The active corpus contains **100 research papers**. The examples below are drawn from the frozen 80-question evaluation.

1. **Numerical:** “What is the total cost across the four construction stages listed in AutoWebWorld's stage-cost breakdown?” The database adds the source values and returns the sourced total.
2. **Chart:** “In Tree Search for Language Model Agents, does most of the initial VisualWebArena success improvement come from introducing a small search budget or from increasing an already large budget?” The answer uses the selected paper's figure evidence and explains the observed trend.
3. **Semantic:** “How do papers use planning or tree search to choose actions? Describe at least two source-backed approaches.” The system retrieves relevant passages and cites each paper separately.

The current v2 run completed **71/80** answers: 25/30 numerical, 23/25 chart, and 23/25 semantic. In the separate offline planner replay, the selected route was fastest on **93/101** equivalent answer operations and within 20% on **97/101**. Those route figures describe database execution only; they are not answer accuracy or whole-request speedup. The [v2 report](results/final-demo-v2.md) includes the grading and timing qualifications.

The separate 50K mock descriptor is for fictional data and database-scale exploration. It is not part of the paper-question evaluation.
