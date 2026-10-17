# Documentation

Start with the current documents below. Older planning notes are grouped under `design/`; frozen studies and development evidence retain their original paths so replay and provenance continue to work.

## Current project

| Document | Purpose |
| --- | --- |
| [Evidence ingestion revision](evidence-ingestion-revision.md) | Current forward plan: VLM-assisted row/series ingestion, engine integration, database operators, optional SQL and aligned mocks |
| [Agent handoff](AGENT_HANDOFF.md) | Proposal references, user guidance, decisions, failed approaches, status, code map and continuation priorities |
| [Implementation status](implementation-status.md) | Current working components and limitations |
| [Final report](final-report.md) | Database contribution, measured results and weak source-answer quality |
| [Method applicability](method-applicability.md) | Exact/approximate eligibility and unsupported query combinations |
| [Demo](demo.md) | Natural-language demonstration sequence |
| [Replay/rebuild guide](replay-and-rebuild.md) | Saved inputs, credentials, isolated rebuild and reproducibility boundaries |
| [Delivery checklist](final-delivery-checklist.md) | Scope of the delivered research prototype |

## Evidence and background

- [Results index](results/README.md): current studies and selected failure/repair reports.
- [Frozen protocols](evaluation/): retained in place because code and reports bind their names/hashes. These are experiment specifications, not new implementation instructions.
- [Design history](design/README.md): original design, roadmap, critique, research and demonstration rationale. Its old status statements are historical.
- [Pilot](pilot/): initial five-paper fixture, schema and query/cost design. It is development/reference material, not the complete current engine schema.
- [Original proposal](../Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf).
- [Cleanup record](cleanup.md): removed checkpoints, preserved historical inputs and validation.

Current facts come from the handoff, implementation status, code and measured reports. Do not treat a count or “next step” in an early plan as current state. Physical execution tests, extraction quality, relevance, semantic attribution and complete-answer correctness are separate claims.
