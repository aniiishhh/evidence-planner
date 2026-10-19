# Evidence Planner

CSE 510 database implementation project: a cost-based planner over **RocksDB and FAISS**, with a natural-language teaching dashboard.

**Active implementation:** the published 100-paper corpus, with 251,514 canonical records in RocksDB and 22,621 FAISS vectors. The original 15-paper pilot is preserved within it. Typed programs execute exact numerical operations; source-linked retrieval and image reading supply prose/chart answers. Of 28,001 measurement candidates, 7,852 numeric index entries are executable; unresolved units or attribution remain guarded.

Catalog routing uses a local lexical metadata index and bounded prompts before model source selection. The engine considers eligible source scans, postings, decimal ordered access, exact subset/global FAISS and linked measurement joins. DeepSeek on inference.net handles query-time model roles.

Schema-aligned mocks are published at 1K/10K/25K/50K measurements; 50K has 231,300 linked records, 52,350 capability memberships and 10,200 real embeddings. Mock operator/scaling results are separate from real-paper answer accuracy. See the [overall results](docs/overall-results.md) for the current 283-question collection, category scores, actual routes and estimator limitations; earlier reports retain their historical results.

## Start here

| Need | Read |
| --- | --- |
| Follow the planned revamp | [12–15-paper pilot and build milestones](docs/revamp-plan.md) |
| Review completed design/migration work | [Evidence contracts and question blueprint](docs/revamp-evidence-contracts.md) · [Migration ledger](docs/revamp-migration-ledger.md) |
| Continue as another agent | [Project handoff](docs/AGENT_HANDOFF.md) |
| Understand current capabilities | [Implementation status](docs/implementation-status.md) |
| Read results and limitations | [Overall results: 283 questions, routes and estimator](docs/overall-results.md) |
| Run the final 26 chart questions | [Final chart set](data/revamp/corpus-v1/qa/chart-demo-v1.json) · [Recorded results](docs/results/curated-chart-v1.txt); run `uv run python scripts/rerun_chart_review.py` |
| Present the project | [Five-minute demo](docs/demo.md) |
| Restore data, replay or rebuild | [Replay/rebuild guide](docs/replay-and-rebuild.md) |
| Find a document or script | [Documentation](docs/README.md) · [Scripts](scripts/README.md) |

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked --all-extras
uv run evidence serve
uv run evidence ask "How does ShowUI select useful visual tokens from a screenshot?"
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/). Try “What latency does WebSight report for its own 7B model on the Showdown/Clicks benchmark?” or “How does WALT discover and construct reusable tools?” No table number is required. To explore fictional evidence separately, run `uv run evidence serve --port 8766 --descriptor data/revamp/mock-attributes-5101/25000/searchable.json`.

`evidence ask` and the dashboard use the same active evidence engine; `ask --json` includes its execution trace. The former text-only baseline is available through `ask --legacy`. Legacy `query`, `explain`, `translate`, `search` and `hybrid` commands remain historical experiments.

The current workspace has the published data; compatible cost-model activation and measured limitations are documented in the current status. **A code-only checkout does not.** Restore or reconstruct the large local inputs using the [replay guide](docs/replay-and-rebuild.md). Fresh interpretation/embedding requests need the private `.env`; use `.env.example` for variable names and never commit credentials.

## Project layout

| Directory | Purpose |
| --- | --- |
| `src/evidence_planner/` | Runtime, planner/operators, source processing and web interface |
| `tests/` | Code and contract checks; focused revamp checks; results in the implementation status |
| `scripts/` | Documented ingestion, experiment and verification entry points |
| `data/` | [Pinned inputs, scoring references and local generated/indexed data](data/README.md) |
| `artifacts/` | Local measured runs, calibrated models and preserved failure records; Git-ignored |
| `docs/` | Current handoff, reports, operating instructions and indexed design history |
| `Proposal/` | Original proposal PDF |

The active engine offers source scans, column postings, decimal ordered access, exact subset/global FAISS access and posting/scan joins. Historical P01–P12 experiments remain available for legacy replay. Choices use eligibility and measured costs when compatible; routes are not artificially rotated. Exact execution over stored claims does not establish correct/complete PDF extraction or scientific comparability. Read the [method boundaries](docs/method-applicability.md) before extending a query.

For code changes, run appropriate tests and `uv run ruff check src tests scripts`. Existing studies are frozen: preserve their inputs, measurements and model/hash bindings. Use the [script guide](scripts/README.md) instead of launching every historical benchmark again.
