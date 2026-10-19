# Documentation

Start with the current documents below. Older planning notes are grouped under `design/`; frozen studies and development evidence retain their original paths so replay and provenance continue to work.

## Current project

| Document | Purpose |
| --- | --- |
| [Fresh accuracy/routing results](results/accuracy-routing-v2.md) | Matched-provider engine vs text RAG, original 283 questions, 12 discovery/linked additions, 50-question NL showcase, and mixed-load route audit |
| [Prior overall results](overall-results.md) | Consolidated 283-question accuracy, full question-to-route ledger, estimator studies, latency, costs and historical RAG comparison |
| [Revamp plan](revamp-plan.md) | Current forward plan: 12–15-paper pilot, staged VLM ingestion, tables/charts/figures/text, new mocks, 26 starting pilot questions and cost-based planner demonstrations; no new query language |
| [Pilot cohort: M1 complete](revamp-pilot-cohort.md) | Frozen 15-paper selection, region inventory, representative source anchors and known layout/caption problems |
| [M2 evidence contracts](revamp-evidence-contracts.md) | Executable design schema, three source-bound examples, numerical/coverage semantics and 26 development question drafts; M3 source/context and M4 table candidates now exist separately |
| [M2a migration ledger](revamp-migration-ledger.md) | Audited dependencies and protected model bindings; keep/replace/archive decisions, new generation layout and rollback/cutover sequence |
| [Earlier ingestion revision](evidence-ingestion-revision.md) | Precursor rationale and prepared ten-region inputs; the revamp plan supersedes its sequence and optional SQL proposal |
| [Agent handoff](AGENT_HANDOFF.md) | Proposal references, user guidance, decisions, failed approaches, status, code map and continuation priorities |
| [Implementation status](implementation-status.md) | Current working components and limitations |
| [Final report](final-report.md) | Database contribution, measured results and weak source-answer quality |
| [Method applicability](method-applicability.md) | Exact/approximate eligibility and unsupported query combinations |
| [Demo](demo.md) | Natural-language demonstration sequence |
| [Replay/rebuild guide](replay-and-rebuild.md) | Active startup/restore guidance, plus clearly labeled historical rebuild instructions |
| [Delivery checklist](final-delivery-checklist.md) | Historical prototype checklist; active-pilot open gates are in implementation status |

## Evidence and background

- [Results index](results/README.md): current studies and selected failure/repair reports.
- [Frozen protocols](evaluation/): retained in place because code and reports bind their names/hashes. These are experiment specifications, not new implementation instructions.
- [Design history](design/README.md): original design, roadmap, critique, research and demonstration rationale. Its old status statements are historical.
- [Pilot](pilot/): initial five-paper fixture, schema and query/cost design. It is development/reference material, not the complete current engine schema.
- [Original proposal](../Proposal/Completeness_Aware_Query_Processingfor_Research_Tables_and_Charts.pdf).
- [Cleanup record](cleanup.md): removed checkpoints, preserved historical inputs and validation.

Current facts come from the handoff, implementation status, code and measured reports. Do not treat a count or “next step” in an early plan as current state. Physical execution tests, extraction quality, relevance, semantic attribution and complete-answer correctness are separate claims.
