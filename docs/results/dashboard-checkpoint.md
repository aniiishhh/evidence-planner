# Visual teaching dashboard verification

October 15, 2026. This is a working implementation checkpoint; the full project remains active.

The dashboard at `http://127.0.0.1:8765/` uses actual `POST /api/run` executions. It is packaged with the Python application and needs no JavaScript build server. `evidence serve --warm-ann` preloads the ANN files; question embedding uses Voyager only when the user explicitly searches.

## Observed live behaviors

| Browser exercise | Observed outcome |
| --- | --- |
| Numerical, mock-1, success, vision, k=5 | P02 posting/fetch selected; all four numerical access paths agree. |
| Numerical frequent-top preset | P04 covering score scan selected. |
| Broad aggregate preset | Three applicable numerical paths agree; aggregate is shown without pretending to hydrate individual observations. |
| Hybrid rare-bottom preset | P09 metadata-first / index nested loop selected. |
| Hybrid frequent-top preset | P10 score-first / index nested loop selected. |
| Semantic, global real-paper text | P06 exact global-first selected; exact references agree. |
| Semantic, WebArena paper filter | P08 exhaustive IVF selected; three exact alternatives agree, recall against Flat = 1. |
| Same filtered query, approximation allowed, no mean-recall minimum | P08 partial IVF selected; 60% recall versus exact in this run. Failure remains visible. |
| Automatic source subset | Five returned claims expanded; an actual source-table PNG decoded successfully through the crop endpoint. |
| Automatic source subset, unknown agent filter | Zero claims; explanatory empty state rendered. |
| Simulated HTTP validation failure in browser verification | Error displayed; previous successful results retained. Route override removed afterward. |
| 390 × 844 viewport | Document scroll width = viewport width; query controls, operator pipeline and evidence remain usable. |
| Keyboard ArrowLeft from Hybrid tab | Semantic tab selected and focused. |
| Reduced-motion preference | Loading animation computed as `none`. |

These are functionality checks and individual requests, not repeated latency benchmarks or independent relevance/accuracy evaluations. The dashboard explicitly labels timing scopes, unknown labels, source reporting groups, and generator truth.

Visible nondecorative text contrast was checked from computed browser colors. The lowest measured ratio was about 6.19:1. A low-contrast decorative separator is hidden from assistive technology. Native form controls, focus outlines, accessible labels, tab keyboard navigation and semantic evidence disclosures are implemented. This is a bounded accessibility check, not a complete assistive-technology certification.

## Reproduction and artifacts

Run `uv run evidence serve --warm-ann`, then ask a question or select one of three visible examples. Browse categories and expand more examples; structured query tabs and mock presets remain under collapsed Advanced query controls. Enable alternative execution to inspect comparisons, or disable it to run only the selected access path. Expand operator work, source evidence and typed query/EXPLAIN. Downloaded execution JSON contains the applied query, provenance and observed work; credentials are never part of it.

Local screenshots are in ignored `output/playwright/`: numerical/semantic desktop, mobile controls/execution and automatic source evidence. Browser state/log files are ignored under `.playwright-cli/`. No simulated error response is part of product execution or benchmark results.

Validation also passed: 25 pytest tests, Ruff on changed Python files, JavaScript syntax check, and a wheel build containing `web/index.html`, `web/style.css` and `web/app.js`.

## Limits still visible

The live automatic structured database now has 1,357 source-cell-grounded claims in 47 papers (246 reporting groups); all 100 papers are text-indexed. The 32-claim automatic pilot remains historical. See [corpus and extrema results](corpus-and-extrema.md) for the current checkpoint. Automatically interpreted measurement coverage and source accuracy remain limited. The current semantic probes and ANN models are development operator tests. Final held-out templates/parameters, independently scored source QA/relevance and broader chart/diagram quality work remain. Mean-recall thresholds never guarantee recall for an individual query, and exact database execution does not certify PDF interpretation.
