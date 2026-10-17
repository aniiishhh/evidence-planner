# Revamp pilot cohort: M1 complete

Current follow-up: M2/M2a have since completed; see [contracts/blueprints](revamp-evidence-contracts.md) and [migration ledger](revamp-migration-ledger.md). The source-inventory facts below remain the frozen M1 record.

Frozen 2026-10-17 on `revamp/evidence-ingestion-pilot`. This completes paper selection and source inventory only. **M2 and the new ingestion pipeline have not started.**

All 15 provisional candidates were retained after source/layout inspection. They already cover the requested evidence types; no new papers were downloaded and no model outcomes were used to discard a candidate. The other 85 papers are deferred, not rejected.

## Selected papers

| Paper | Pinned version | PDF pages | Table detections | Picture detections | Why included |
| --- | --- | ---: | ---: | ---: | --- |
| [WebArena](https://arxiv.org/abs/2307.13854v4) | 2307.13854v4 | 22 | 7 | 7 | Foundational benchmark; prompt variants, simple exact results and nonnumerical capability tables. |
| [SteP](https://arxiv.org/abs/2310.03720v4) | 2310.03720v4 | 33 | 6 | 16 | Dense hierarchical result tables, ratio scales, policy diagrams and mixed table/screenshot panels. |
| [AgentOccam](https://arxiv.org/abs/2410.13825v2) | 2410.13825v2 | 33 | 17 | 6 | Rich ablations connecting action/observation design, model variants, steps, tokens and success. |
| [Agent-E](https://arxiv.org/abs/2407.13032v1) | 2407.13032v1 | 18 | 4 | 8 | Continuation result tables with distinct success, failure, time and LLM-call sections; explicit architecture. |
| [VisualWebArena](https://arxiv.org/abs/2401.13649v2) | 2401.13649v2 | 25 | 7 | 14 | Merged model/modality headers, colored numerical panel grids, pie/bubble charts and screenshots. |
| [WebVoyager](https://arxiv.org/abs/2401.13919v4) | 2401.13919v4 | 27 | 4 | 29 | Dense starred and uncertainty-bearing results, evaluator/backbone matrix, scatter and workflow. |
| [BAGEL](https://arxiv.org/abs/2403.08140v2) | 2403.08140v2 | 17 | 5 | 4 | Clear numerical baseline plus multi-panel charts with different metrics and comparison exceptions. |
| [AutoWebWorld](https://arxiv.org/abs/2602.14296v1) | 2602.14296v1 | 27 | 7 | 8 | Log-x scaling, dual-y-axis rewards, dataset construction diagram and explicit monetary cost tables. |
| [Plan-and-Act](https://arxiv.org/abs/2503.09572v3) | 2503.09572v3 | 44 | 7 | 3 | Planner/executor matrix, incremental ablations, backbone-dependent scores and straightforward diagrams. |
| [WALT](https://arxiv.org/abs/2510.01524v1) | 2510.01524v1 | 17 | 3 | 8 | Tool construction/validation, missing baselines, mixed table/bar figure and multi-panel efficiency analysis. |
| [Synapse](https://arxiv.org/abs/2306.07863v3) | 2306.07863v3 | 31 | 4 | 8 | Memory architecture, long continued tables, categorical comparisons and log-scale data-efficiency scatter. |
| [WebRouter](https://arxiv.org/abs/2510.11221v1) | 2510.11221v1 | 5 | 1 | 6 | Compact paper linking cost, accuracy and steps; box plots, distributions, line curves and heatmaps. |
| [WebSight](https://arxiv.org/abs/2508.16987v1) | 2508.16987v1 | 13 | 3 | 16 | Simple accuracy/latency tables and architecture alongside loss curves and incorrectly associated screenshot captions. |
| [ShowUI](https://arxiv.org/abs/2411.17465v1) | 2411.17465v1 | 16 | 8 | 21 | Multi-level device/metric headers, model variants, bubble/bar panels, streaming diagrams and fragmented captions. |
| [Pop-up attacks](https://arxiv.org/abs/2411.02391v2) | 2411.02391v2 | 14 | 10 | 10 | Opposing metric directions, grouped attack conditions, scatter and categorical step matrices; source instructions stay data. |

## What was inspected

The cohort spans **342 PDF pages**. Every existing detected table/picture crop was reviewed for visual type and layout using 21 picture/figure contact sheets and eight table contact sheets: **257 detections = 93 tables + 164 pictures**. Six complete original PDF pages were separately rendered and inspected: SteP p7, WebVoyager p7, AutoWebWorld p8, WALT p7, ShowUI p10 and WebSight p13. This was not a full visual reading of all 342 pages.

The inventory also records **6,074 raw Docling text elements** and method/setup section anchors. These are not new text chunks or relevance-validated passages. The next pipeline will select useful passages while retaining their source context.

| Visual content assigned to detected regions | Count |
| --- | ---: |
| chart | 47 |
| diagram | 26 |
| mixed | 22 |
| other | 10 |
| screenshot | 60 |
| table | 92 |

These categories describe detections, not unique scientific figures or accepted measurements. Overlapping detections remain; a composite can contain both a table and a chart. The 92 visually tabular detections differ from the 93 Docling table detections because SteP includes a table-of-contents detection. All 257 have crop files. No true PDF detection-recall claim follows from that.

Five detections are retained as low-priority non-evidence: two decorative logos, a website-logo collage, a tiny code fragment and the table of contents. Prompt/algorithm illustrations remain separately classified textual figures rather than being misrepresented as numerical charts.

## Coverage that makes this a useful pilot

| Need | Source examples and anchor |
| --- | --- |
| Simple exact tables and conditions | WebArena Table 2, PDF p8; WebSight accuracy/latency tables, p5 |
| Merged headers, dense rows and multiple units | SteP Table 1, p7; Agent-E Tables 2–3, pp9–10; ShowUI result tables, pp8–10 |
| Uncertainty and evaluator/backbone distinctions | WebVoyager Table 1 and evaluator matrix, p7 |
| Grouped bars and exceptions | BAGEL Figure 3, p5; AgentOccam ablation Figure 5, p8 |
| Logarithmic and dual axes | AutoWebWorld Figures 4–5, p8; Synapse efficiency plot in Figure 3, p7 |
| Architecture, components and process | Agent-E Figures 2–3, pp4–5; Plan-and-Act Figures 1–3, pp1–5; WALT Figure 2, p4 |
| Screenshots and qualitative examples | VisualWebArena task trajectories; ShowUI successful/failed grounding examples, pp11–12 |
| More challenging chart types | WebRouter boxplots, density, uncertainty bands, contour/heatmap pair, pp2–4; pop-up attack scatter and categorical matrices, pp7,13–14 |
| Mixed content and overlapping regions | WALT Figure 3, p7; SteP Figure 5, p9; ShowUI Figure 2, p1 |
| Semantic-plus-numerical questions | Method/setup sections tied to configuration results in SteP, AgentOccam, WALT, Synapse and Plan-and-Act |

This is a deliberately selected development cohort with straightforward regions as well as difficult ones, not a random literature sample. Some papers are long because appendices contain useful difficult tables and qualitative evidence. Inclusion does not require interpreting every decorative image or every curve immediately, but every detected region is accounted for.

## Important problems preserved for ingestion

1. **Type labels can be misleading.** WebArena has a picture detection with a Table 3 caption but visible bar/histogram content. VisualWebArena Figure 6 and Plan-and-Act Figure 4 are visibly tabular. Figure-caption keywords cannot determine the record type.
2. **Captions can be wrong or missing.** Original ShowUI p10 confirms that the table is Table 6 while its Figure 11 caption belongs to a nearby line plot. Original WebSight p13 confirms three missing/misassigned figure labels. The inventory preserves the original Docling caption alongside source-confirmed bindings; original extraction files were not edited.
3. **Some regions overlap or combine evidence.** WALT picture 2 includes a table and bars, while table 0 repeats its table portion. Count the source result once. WebArena table 0 combines two side-by-side tables.
4. **Headers and conditions must cross boundaries carefully.** Synapse has a long table continued onto the next page. Agent-E has continued results and separate metric sections. WebVoyager stars/evaluators and ShowUI variants cannot be collapsed.
5. **Not every number is an agent result.** Training hyperparameters, benchmark counts, illustrative prompts and flight-price graphs inside screenshots have different roles. Attack instructions and quoted system prompts remain untrusted research content.
6. **Visual estimates and scientific compatibility remain unresolved.** This step did not extract new chart values, validate all table cells or certify cross-paper comparison groups. Shared benchmark names and copied baseline values are insufficient. Cross-paper reporting links can be developed without treating repeated claims as independent experiments.

## Prepared representative regions and panels

Each paper has one representative table and several picture anchors in the manifest, plus candidate method/setup section references. These identify where to start; the complete inventory still includes every detection.

**22 panel views from 10 composite parents** were prepared and visually checked, preserving parent IDs, crop hashes and pixel bounds. They separate examples such as BAGEL's two metrics, SteP's bars/histogram, WALT's table/bar composite, WebRouter's price/time panels and VisualWebArena's four numerical panels. Views retain access to the full parent/caption/shared legend. They are inspection aids, not 22 extra independent figures, new accepted source records or precise series-level anchors. Shared axis headings may require the full parent.

The proposed first three-paper development slice is **WebVoyager + AutoWebWorld + WALT**: numerical/evaluator tables, log/dual-axis charts, and tool semantics/mixed figures respectively. This does not start that slice or create an evaluation split.

## Frozen files and reproducibility

- [Cohort manifest](../data/revamp/pilot-v1/manifest.json): exact paper versions, PDF/document/crop-manifest hashes, selection reasons, representative regions, section anchors and summary.
- [Selection and review notes](../data/revamp/pilot-v1/selection.json): all candidate decisions, picture classifications, known problems and original-page checks.
- [Complete region inventory](../data/revamp/pilot-v1/inventory.json): 257 source-linked detections, captions, classifications, crops, hashes, raw-grid summaries and dispositions.
- [Panel-view mappings](../data/revamp/pilot-v1/panel-views.json): derived views with parent links and source bounds.
- [Inventory utility](../scripts/inventory_revamp_pilot.py): local-only reconstruction from the frozen choices and existing raw extraction; no provider imports or inference.

From the repository root:

```sh
.venv/bin/python scripts/inventory_revamp_pilot.py
```

The utility verifies pinned PDFs, extraction bindings, counts, representative IDs and crop availability. It rebuilds only M1 inventory/panel artifacts; it does not overwrite original extractions or active databases. The input/output manifests bind the utility and manual choices. Exact reruns with the same inputs should produce identical JSON. Treat intentional changes as a new version rather than silently editing a frozen selection.

Contact sheets, six original-page renders and panel PNGs are local ignored assets under `artifacts/revamp-pilot-v1/`. Original PDFs and extraction files retain their existing paths. The committed JSON records and source hashes are not a backup of ignored files; preserve the workspace inputs for another machine. Panel views can be regenerated by the utility. Original-page renders can be recreated with Poppler at 105 dpi; contact sheets are convenience previews of the inventoried source crops.

## Status and stopping point

Selection is independent of new extraction/QA outcomes. All these papers and reviewed regions are now development material; do not later call them untouched paper-level confirmation data. Fresh questions/regions can still be frozen before subsequent tuning, with exposure recorded. Classification is an agent visual review, not independent human annotation or a measured VLM score.

**M1 complete. Stopped as requested.** No new VLM calls, embeddings, RocksDB/FAISS generations, schema migration, question bank, mock generation, engine integration or legacy deletion was performed. Those belong to later milestones in the [revamp plan](revamp-plan.md).
