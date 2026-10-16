# Evidence explorer cleanup

The default flow is one question, three examples, then the answer and its source results. Repeated welcome instructions, the promotional plan-library heading and explanatory footer blocks were removed. Categories, more examples, query settings, the plan reference and corpus details remain available.

Result navigation now separates Results, Planner and Query details. The answer keeps an exactness/approximation label and a selected-plan shortcut. Planner retains the operator pipeline, estimated/observed costs, misses, timing boundaries, work counters, match distribution and coverage limitations. Query details retains interpretation, typed requests, EXPLAIN and JSON export. These views change presentation only; they do not execute new queries. Advanced query-type tab handlers were scoped to their own tabs to preserve that boundary.

Technical source IDs and extraction status remain inside source details. The collapsed rows show readable source labels and page numbers. Synthetic data, automatic extraction and audited fixture strata stay distinct.

Verification uses the running local engine: a natural-language hybrid query executes, Results opens by default, clicking Planner preserves the same answer, arrow-key navigation opens Query details, and the three panels expose only the selected view. Three examples remain visible, query settings start collapsed, and 390-pixel/mobile and desktop checks show no horizontal page overflow. Screenshots are under `output/playwright/`; the backend API suite and JavaScript syntax check also run. Source-quality work and final delivery remain separate, unfinished project tasks.
