# Evidence Query Lab

## Register

product

## Users

Anish and CSE 510 reviewers explore a database implementation, compare execution strategies and inspect research evidence. The interface should teach the planner's decisions through real interactions and measured work.

## Product Purpose

Make cost-based planning observable across numerical, semantic and hybrid queries over RocksDB and FAISS. Users change query conditions, inspect estimates versus execution, and trace answers to their source. Controlled mock workloads and real-paper evidence remain clearly identified.

## Brand Personality

Visual, explanatory, exploratory. The user explicitly chose a visual teaching dashboard, with standard accessibility and no reference interface to imitate.

## Anti-references

No additional visual reference constraints were requested. Avoid an opaque wall of query logs, decorative metrics without evidence, and demonstrations that hide poor estimates or approximate-search failures.

## Design Principles

- Start with one natural-language question, three example questions and an expandable example list. Categories help browse examples; technical controls are optional.
- Present the answer first, then the detailed execution trace. Ask one short follow-up when a numerical study is ambiguous.
- Show the chosen access path and the work it performs before exposing raw diagnostics.
- Teach how selectivity, score correlation, result limits and quality contracts change valid choices.
- Compare estimates with real execution, including cases where the chosen plan loses.
- Keep exactness, extraction reliability and source comparability distinct.
- Make source evidence and frozen predicate provenance easy to inspect.
- Keep the default result compact. Separate Results, Planner and Query details with keyboard-operable tabs; place the selected-plan shortcut beside the answer.
- Avoid repeated onboarding copy, promotional headings and exposed implementation IDs. Keep detailed work counters and provenance available on demand.
- Collapse examples and query settings after a successful run. Keep source crops before optional record metadata, and show the operator flow without decorative cards.

## Accessibility & Inclusion

Keyboard-operable native controls, readable contrast, visible focus, meaningful labels, accessible tables, non-color status indicators, reduced motion and responsive layouts. No additional accommodations were requested.

## Natural question scope

Users do not need table/figure numbers or extraction IDs. Resolve ordinary paper- or method-level questions from titles, captions, metrics and configuration fields; expose the source location with the answer. Ask about a benchmark or metric only when the question is genuinely ambiguous. Explicit table/figure references remain optional constraints, chiefly useful for reproducible evaluation.
