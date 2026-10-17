"use strict";

const $ = (id) => document.getElementById(id);
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const fmt = (n, digits = 2) =>
  Number.isFinite(n)
    ? n.toLocaleString(undefined, { maximumFractionDigits: digits })
    : "—";
const ms = (n) =>
  Number.isFinite(n) ? `${fmt(n, n < 1 ? 3 : 2)} ms` : "Uncalibrated";
const unitLabel = (unit) =>
  ({
    percent: "%",
    percentage_points: "percentage points",
    relative_percent: "% relative change",
    source_scale_unresolved: "printed scale",
    tokens_per_step: "tokens / step",
    tokens_per_action: "tokens / action",
  })[unit] || unit;
const option = (value, label) =>
  `<option value="${esc(value)}">${esc(label)}</option>`;
const state = {
  catalog: null,
  kind: "numerical",
  busy: false,
  embedding: null,
  result: null,
  applied: null,
  category: "all",
  interpretation: null,
  pages: [],
  pageIndex: 0,
};
const names = {
  P01: "Full scope scan",
  P02: "Postings + fetch",
  P03: "Ordered score scan",
  P04: "Covering score scan",
  P05: "Filter, then exact search",
  P06: "Exact search, then filter",
  P07: "HNSW search",
  P08: "IVF search",
  P09: "Metadata first",
  P10: "Score order first",
  P11: "Materialized summary",
  P12: "Versioned query cache",
  C01: "Scan source columns",
  C02: "Probe named rows",
  C03: "Rank, then project",
};
const lessons = {
  P01: "Reads every observation in the scope, then applies filters and ranks or aggregates.",
  P02: "Uses a selective metadata posting list to fetch fewer complete observations.",
  P03: "Walks scores in order, fetching observations until enough valid matches are found.",
  P04: "Checks filters directly in the ordered covering index, avoiding full observation fetches.",
  P05: "Reads RocksDB metadata postings, builds a FAISS Flat subset, and compares every eligible vector.",
  P06: "Searches the global exact FAISS index, checks metadata for returned candidates, and expands the prefix when needed.",
  P07: "Traverses a FAISS HNSW graph and post-filters candidates. Nearest neighbors can be missed.",
  P08: "Uses a FAISS IVF index with a metadata ID selector. Probing every unquantized list permits an exact variant.",
  P09: "Applies metadata filters first, joins configurations to frozen semantic decisions, then ranks qualifying observations.",
  P10: "Walks score order first and checks the frozen semantic condition until enough qualifying configurations are found.",
  P11: "Reads a previously populated aggregate summary, tied to this corpus generation and query policy.",
  P12: "Reads the full result of an identical query from a generation-bound cache.",
  C01: "Reads the selected source columns and joins their literal row fields.",
  C02: "Uses configuration postings to fetch the named rows in each source column.",
  C03: "Ranks on one source column before fetching the other columns for the winning rows.",
};
const operatorHelp = {
  SourceColumns: "Explicit paper, tables and measurements",
  SourceRows: "Literal source configuration fields",
  NativeColumnScan: "Cost-selected RocksDB access",
  MetadataPostingProbes: "Configuration postings and fetches",
  LiteralRowJoin: "Keep variants and conditions distinct",
  ProjectCells: "Preserve units and missing values",
  NativeTopK: "Rank within one source column",
  LateRowProbes: "Fetch only the selected rows",
  ScopeScan: "RocksDB observations",
  PostingScan: "RocksDB metadata index",
  Fetch: "Full observation reads",
  ScoreScan: "RocksDB ordered index",
  CoveringScan: "RocksDB covering index",
  Filter: "Check query conditions",
  TopKOrAggregate: "Rank or summarize",
  Minimum: "Smallest qualifying stored value",
  Maximum: "Largest qualifying stored value",
  Count: "Count qualifying claims",
  Sum: "Sum qualifying claim values",
  Mean: "Mean over qualifying claims",
  SafeStop: "Prove no better result remains",
  MetadataSubset: "RocksDB postings",
  BuildFlat: "Build subset FAISS index",
  ExactCosine: "Compare all subset vectors",
  TieResolve: "Stable score / ID order",
  GlobalFlatPrefix: "FAISS exact global search",
  PostFilter: "Check returned metadata",
  Expand: "Increase candidate budget",
  HNSW: "FAISS graph traversal",
  IVFFlat: "FAISS inverted lists",
  IDSelector: "Eligible vector positions",
  Probe: "Search selected lists",
  Metadata: "RocksDB filter access",
  ConfigurationSemijoin: "Join on configuration ID",
  SemanticPolicy: "Read frozen true / false / unknown",
  NumericalTopK: "Rank qualifying observations",
  ScoreOrder: "RocksDB score order",
  VersionedMaterializedSummary: "Generation-bound aggregate",
  VersionedFullQueryCache: "Generation-bound result",
  IntervalSeek: "Jump to the value boundary",
  RangePage: "Return one exact page",
  ExactDifference: "Subtract explicit operands",
};

async function api(path, body) {
  const response = await fetch(
    path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const payload = await response.json();
  if (!response.ok)
    throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}
function status(text, stale = false) {
  $("status").textContent = text;
  $("status").classList.toggle("stale", stale);
}
function group() {
  const groups = state.catalog.datasets[$("dataset").value]?.groups || [];
  return groups.find(
    (g) =>
      `${g.scope_type}:${g.scope_id}` === $("scope").value &&
      g.metric_id === $("metric").value,
  );
}
function datasetOptions() {
  const count = (d) => fmt(state.catalog.datasets[d]?.manifest.rows || 0, 0);
  const labels = {
    mock: `${count("mock")} mock observations`,
    fixture: `${count("fixture")} audited fixture claims`,
    automatic: `${count("automatic")} automatically linked claims`,
  };
  const available = Object.keys(state.catalog.datasets).filter(
    (d) => state.kind !== "hybrid" || state.catalog.predicate_policies[d],
  );
  const previous = $("dataset").value;
  $("dataset").innerHTML = available
    .map((d) => option(d, labels[d] || d))
    .join("");
  $("dataset").value = available.includes(previous)
    ? previous
    : available.includes("mock")
      ? "mock"
      : available[0];
  scopeOptions();
}
function scopeOptions(preferred) {
  const data = state.catalog.datasets[$("dataset").value];
  if (!data) return;
  const scopes = [
    ...new Map(
      data.groups.map((g) => [`${g.scope_type}:${g.scope_id}`, g]),
    ).values(),
  ];
  $("scope").innerHTML = scopes
    .map((g) =>
      option(
        `${g.scope_type}:${g.scope_id}`,
        `${(g.scope_label || g.title)?.replace("Controlled synthetic study: ", "") || g.scope_id} (${g.scope_type})`,
      ),
    )
    .join("");
  if (
    preferred &&
    scopes.some((g) => `${g.scope_type}:${g.scope_id}` === preferred)
  )
    $("scope").value = preferred;
  $("dataset-help").textContent =
    $("dataset").value === "mock"
      ? "Generator truth. Interconnected methods, models, configurations, runs and conflicting source reports."
      : $("dataset").value === "fixture"
        ? "Source-audited development fixture. Reporting groups do not establish cross-paper comparability."
        : "Model-assisted table linking. Accepted token and unit checks do not establish full extraction accuracy.";
  const policy = state.catalog.predicate_policies[$("dataset").value];
  if (policy) {
    $("predicate").value = policy.predicate_id.replaceAll("_", " ");
    $("policy-help").textContent =
      `${policy.provenance}. Unknown labels are excluded. ${Object.entries(
        policy.decisions || {},
      )
        .map(([k, v]) => `${fmt(v, 0)} ${k}`)
        .join(" / ")}.`;
  }
  metricOptions();
}
function metricOptions() {
  const groups = state.catalog.datasets[$("dataset").value].groups.filter(
    (g) => `${g.scope_type}:${g.scope_id}` === $("scope").value,
  );
  const previous = $("metric").value;
  $("metric").innerHTML = groups
    .map((g) =>
      option(
        g.metric_id,
        `${g.metric_name || g.metric_id.replaceAll("-", " ")}${g.unit && g.unit !== "source_scale_unresolved" ? ` (${unitLabel(g.unit)})` : ""}`,
      ),
    )
    .join("");
  $("metric").value = groups.some((g) => g.metric_id === previous)
    ? previous
    : groups.some((g) => g.metric_id === "success")
      ? "success"
      : groups[0].metric_id;
  metricChanged();
}
function metricChanged() {
  const g = group();
  $("direction").value = g?.direction || "higher";
  const previous = $("modality").value;
  const values = Object.keys(g?.modalities || {});
  $("modality").innerHTML =
    option("", "All modalities") +
    values.map((v) => option(v, `${v} (${fmt(g.modalities[v], 0)})`)).join("");
  if (values.includes(previous)) $("modality").value = previous;
}
function contractChanged() {
  const approximate = $("contract").value === "approximate";
  $("recall-control").hidden = !approximate;
  $("recall").disabled = state.busy || Number($("k").value) !== 5;
}
function kindChanged(kind, execute = true) {
  state.kind = kind;
  if (execute) {
    state.result = null;
    $("results").hidden = true;
  }
  $("error").hidden = true;
  for (const tab of document.querySelectorAll("[role=tab][data-kind]")) {
    const selected = tab.dataset.kind === kind;
    tab.setAttribute("aria-selected", selected);
    tab.tabIndex = selected ? 0 : -1;
  }
  $("advanced-panel").setAttribute("aria-labelledby", `tab-${kind}`);
  $("numeric-controls").hidden = kind === "semantic";
  $("semantic-controls").hidden = kind !== "semantic";
  $("hybrid-controls").hidden = kind !== "hybrid";
  $("direction-control").hidden = kind === "semantic";
  $("operation-controls").hidden = kind === "hybrid";
  $("ranking-controls").hidden = false;
  $("examples").hidden = kind === "semantic";
  $("kind-description").textContent = {
    numerical:
      "Rank or aggregate stored source claims within one explicit scope.",
    semantic:
      "Compare vector access paths over the actual extracted paper text.",
    hybrid: "Join stored scores to configuration-level semantic decisions.",
  }[kind];
  $("run").innerHTML =
    `${kind === "semantic" ? "Search paper text" : "Run query"} <span aria-hidden="true">→</span>`;
  if (kind !== "semantic") datasetOptions();
  else
    status(
      "Enter a topic, then search. Exactness describes stored vectors; relevance remains a separate question.",
    );
  operationChanged();
  contractChanged();
  if (kind !== "semantic" && execute) runQuery();
}
function operationChanged() {
  const aggregate =
    state.kind === "numerical" && $("operation").value !== "topk";
  $("ranking-controls").hidden = aggregate;
  $("k").required = !aggregate;
  document.querySelector("[data-example=broad]").hidden =
    state.kind === "hybrid";
}
function numericQuery() {
  const g = group();
  if (!g) throw new Error("Choose an available study and measurement.");
  const filters = {};
  if ($("modality").value) filters.modality = $("modality").value;
  if ($("agent").value) filters.agent_kind = $("agent").value;
  const op = state.kind === "hybrid" ? "topk" : $("operation").value;
  return {
    metric_id: g.metric_id,
    [g.scope_type === "comparison" ? "comparison_scope" : "reporting_group"]:
      g.scope_id,
    filters,
    operation: op === "topk" ? "topk" : "aggregate",
    aggregate: op === "topk" ? "count" : op,
    direction: $("direction").value,
    k: Number($("k").value),
    include_conflicts: $("conflicts").checked,
  };
}
function busy(value) {
  state.busy = value;
  $("controls").disabled = value;
  $("natural-controls").disabled = value;
  $("ask").innerHTML = value
    ? "Working on your question…"
    : 'Ask question <span aria-hidden="true">→</span>';
  $("loading").hidden = !value;
  $("results").setAttribute("aria-busy", value);
  for (const button of document.querySelectorAll(
    "[data-kind], [data-example], [data-question-index], [data-category], [data-scope-choice]",
  ))
    button.disabled = value;
  $("run").innerHTML = value
    ? "Executing query…"
    : `${state.kind === "semantic" ? "Search paper text" : "Run query"} <span aria-hidden="true">→</span>`;
  if (!value) contractChanged();
}
async function runQuery(prepared = null, interpretation = null, pageIndex = null) {
  if (state.busy || !state.catalog) return;
  if (!prepared && !$("query-form").reportValidity()) return;
  $("error").hidden = true;
  busy(true);
  status("Planning and executing actual access paths…");
  try {
    let request = prepared ? structuredClone(prepared) : null,
      embedding = null;
    if (state.kind === "semantic") {
      const question = $("question").value.trim();
      if (!question)
        throw new Error("Enter a topic to search for in the papers.");
      if (!state.embedding || state.embedding.question !== question) {
        status(
          "Embedding the question with Voyager. Source text is already indexed…",
        );
        state.embedding = {
          question,
          ...(await api("/api/embed", { question })),
        };
      }
      embedding = state.embedding;
      const query = request?.query || {
        result_unit: "chunks",
        filters: $("paper").value ? { paper_id: $("paper").value } : {},
        k: Number($("k").value),
        mode: $("contract").value,
      };
      if (
        !prepared &&
        query.mode === "approximate" &&
        query.k === 5 &&
        $("recall").value !== ""
      )
        query.minimum_mean_recall = Number($("recall").value);
      request = {
        query,
        vector: embedding.vector,
        query_model: embedding.model,
      };
      status("Comparing FAISS search paths and reading evidence from RocksDB…");
    } else if (!request) {
      const numerical = numericQuery();
      const policy = state.catalog.predicate_policies[$("dataset").value];
      request = {
        dataset: $("dataset").value,
        query:
          state.kind === "hybrid"
            ? {
                numerical,
                predicate_id: policy.predicate_id,
                policy_generation: policy.generation,
                distinct_configurations: $("distinct").checked,
              }
            : numerical,
      };
    }
    request.all_plans = $("compare").checked;
    const result = await api("/api/run", request);
    state.result = result;
    const appliedNumeric = state.kind === "hybrid" ? request.query.numerical : request.query;
    const appliedGroup = state.kind === "semantic" ? null : state.catalog.datasets[request.dataset].groups.find(g =>
      g.metric_id === appliedNumeric.metric_id && g.scope_id === (appliedNumeric.comparison_scope || appliedNumeric.reporting_group) &&
      g.scope_type === (appliedNumeric.comparison_scope ? "comparison" : "reporting"));
    state.applied = {
      dataset: request.dataset || "corpus",
      kind: state.kind,
      question: interpretation?.question || embedding?.question,
      interpretation,
      embedding: embedding
        ? {
            model: embedding.model,
            replayed: embedding.replayed,
            client_ms: embedding.client_ms,
            original_request_ms: embedding.original_request_ms,
          }
        : null,
      compared: request.all_plans,
      group: appliedGroup ? { ...appliedGroup } : null,
    };
    if (pageIndex === null) {
      state.pages = [structuredClone(request)];
      state.pageIndex = 0;
    } else {
      state.pages[pageIndex] = structuredClone(request);
      state.pageIndex = pageIndex;
    }
    render(result);
    $("example-browser").open = false;
    $("advanced-query").open = false;
    status(
      `Query complete. ${Object.keys(result.actual).length} execution ${Object.keys(result.actual).length === 1 ? "path" : "paths"} measured.`,
    );
    if (interpretation) {
      $("answer-title").focus({ preventScroll: true });
      document.querySelector(".answer-overview").scrollIntoView({
        behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
          ? "auto"
          : "smooth",
        block: "start",
      });
    }
  } catch (error) {
    $("error").textContent =
      error.message || "The local engine could not complete this query.";
    $("error").hidden = false;
    status(
      state.result
        ? "Query failed. The previous successful execution remains below."
        : "Query failed. Adjust the controls or retry.",
    );
  } finally {
    busy(false);
  }
}
function candidateKey(candidate) {
  if (candidate.join) return `${candidate.plan}:${candidate.join}`;
  if (candidate.plan === "P08")
    return `${candidate.plan}:nprobe=${candidate.parameters.nprobe}`;
  if (candidate.plan === "P07")
    return `${candidate.plan}:ef_search=${candidate.parameters.ef_search}`;
  return candidate.plan;
}
function resultKey(result) {
  return candidateKey({
    plan: result.plan,
    join: result.join,
    parameters: result.parameters,
  });
}
function detailName(c) {
  if (c.join)
    return c.join === "index_nested_loop"
      ? "Index nested loop"
      : "Hash semijoin";
  if (c.plan === "P08")
    return `${c.parameters?.nprobe ?? "?"} lists probed${c.exact ? " · exhaustive" : ""}`;
  if (c.plan === "P07")
    return `Search breadth ${c.parameters?.ef_search ?? "?"}`;
  return "";
}
function render(r) {
  $("results").hidden = false;
  $("welcome").hidden = true;
  resultView("answer");
  renderAnswer(r);
  const { explain: e, selected_result: s } = r;
  const selected = e.candidates.find((c) => candidateKey(c) === resultKey(s));
  const kind = state.applied.kind;
  const numeric = kind === "hybrid" ? r.query.numerical : r.query;
  $("query-context").textContent =
    kind === "semantic"
      ? `${fmt(state.catalog.vector_index.count, 0)} real text chunks · ${$("paper").selectedOptions[0].text}`
      : `${state.applied.dataset === "mock" ? "Synthetic study" : "Source reporting group"} · ${state.applied.group.metric_name || numeric.metric_id}`;
  $("decision-title").textContent = `${s.plan} · ${names[s.plan]}`;
  const exact = kind === "hybrid" || s.complete;
  $("exactness").textContent =
    kind === "hybrid"
      ? "Exact under frozen policy"
      : exact
        ? "Exact over stored data"
        : `Approximate${s.recall_vs_exact != null ? ` · ${fmt(s.recall_vs_exact * 100)}% recall` : " neighbors"}`;
  $("exactness").classList.toggle("exact", exact);
  $("result-contract").textContent = $("exactness").textContent;
  $("result-contract").classList.toggle("exact", exact);
  $("plan-shortcut").textContent =
    `${s.plan} · ${names[s.plan]} · ${ms(s.elapsed_ms)} →`;
  $("decision-reason").textContent =
    `${lessons[s.plan]} ${selected?.estimated_ms != null ? `Lowest estimate of ${e.candidates.length} eligible paths.` : "No matching calibration; using the exact fallback."}`;
  const ops =
    selected?.operators || state.catalog.plans[s.plan]?.operators || [];
  $("pipeline").innerHTML = ops
    .map(
      (op) =>
        `<li><div class="operator"><span>${esc(op === "TopKOrAggregate" ? "Top k / aggregate" : op.replace(/([a-z])([A-Z])/g, "$1 $2"))}</span><small>${esc(operatorHelp[op] || "Local execution operator")}</small></div></li>`,
    )
    .join("");
  $("timing").innerHTML =
    `<span><strong>${ms(e.planning_ms)}</strong> planning</span><span><strong>${ms(s.elapsed_ms)}</strong> chosen execution</span><span><strong>${ms(r.hydration_ms)}</strong> evidence read</span><span><strong>${ms(r.request_ms)}</strong> server request${state.applied.compared ? " incl. alternatives" : ""}</span>`;
  if (kind === "source_table")
    $("timing").innerHTML = `<span><strong>${ms(e.planning_ms)}</strong> planning</span><span><strong>${ms(s.child_elapsed_ms)}</strong> access paths</span><span><strong>${ms(s.outer_elapsed_ms)}</strong> projection & join</span><span><strong>${ms(r.request_ms)}</strong> server request${state.applied.compared ? " incl. alternatives" : ""}</span>`;
  if (r.reuse?.status === "populated_after_complete_execution") {
    $("timing").innerHTML +=
      `<span><strong>${ms(r.reuse.population_ms)}</strong> save complete result</span>`;
  }
  $("coverage-note").textContent =
    s.coverage_reason ||
    (s.exactness_certificate
      ? "Every IVF list was searched with an exact selector over unquantized vectors."
      : s.qualification || "");
  const reuseNotes = {
    populated_after_complete_execution:
      " Saved for identical repeats. Saving time is included in the server request; the planner still compares costs on a repeat.",
    present_but_bypassed_by_cost:
      " A cached result was available. The chosen route had lower estimated cost.",
  };
  $("coverage-note").textContent += reuseNotes[r.reuse?.status] || "";
  $("embedding-note").hidden = kind !== "semantic";
  if (kind === "semantic") {
    const emb = state.applied.embedding;
    $("embedding-note").textContent =
      `Question vector: ${emb.model}. Prepared in ${ms(emb.client_ms)} (${emb.replayed ? "provider-cache replay" : "fresh Voyager request"}), then reused for unchanged question text. Original request: ${ms(emb.original_request_ms)}. Embedding time is separate from search and is not re-incurred for filter changes.`;
  }
  renderCosts(r);
  renderHistogram(r, numeric);
  renderEvidence(r);
  renderArithmetic(r);
  $("page-actions").hidden = numeric.operation !== "range";
  $("previous-page").disabled = state.pageIndex === 0;
  $("next-page").disabled = !s.has_more;
  $("page-label").textContent = `Page ${state.pageIndex + 1}${s.has_more ? " · more results available" : " · end of results"}`;
  $("raw").textContent = JSON.stringify(
    {
      applied: state.applied,
      query: r.query,
      explain: r.explain,
      selected_result: r.selected_result,
      reuse: r.reuse,
      qualification: r.qualification,
    },
    null,
    2,
  );
}
function renderCosts(r) {
  const selectedKey = resultKey(r.selected_result);
  const candidates = new Map(
    r.explain.candidates.map((c) => [candidateKey(c), c]),
  );
  const rows = [
    ...new Set([...candidates.keys(), ...Object.keys(r.actual)]),
  ].map((key) => ({ key, c: candidates.get(key), a: r.actual[key] }));
  const max = Math.max(
    0.001,
    ...rows.flatMap(({ c, a }) => [c?.estimated_ms || 0, a?.elapsed_ms || 0]),
  );
  $("cost-chart").innerHTML = rows
    .map(({ key, c, a }) => {
      const pid = c?.plan || a.plan;
      const detail = detailName(c || a);
      return `<div class="cost-row ${key === selectedKey ? "chosen" : ""}"><div class="cost-label"><strong>${esc(pid)}</strong>${key === selectedKey ? '<span class="chosen-label">Chosen</span>' : ""}<small>${esc(names[pid])}</small>${detail ? `<small>${esc(detail)}</small>` : ""}</div><div class="bar-group" aria-hidden="true">${c?.estimated_ms != null ? `<div class="bar estimate" style="width:${(100 * c.estimated_ms) / max}%"></div>` : '<div style="height:9px"></div>'}${a ? `<div class="bar actual" style="width:${(100 * a.elapsed_ms) / max}%"></div>` : '<div style="height:9px"></div>'}</div><div class="bar-value"><span><span class="sr-only">Estimated: </span>${c?.estimated_ms != null ? ms(c.estimated_ms) : "No estimate"}</span><span><span class="sr-only">Observed: </span>${a ? ms(a.elapsed_ms) : "Not executed"}</span></div></div>`;
    })
    .join("");
  $("comparison-note").textContent =
    "Local execution times. Alternative plans run afterward and may benefit from warm caches.";
  const eligible = rows
    .filter(({ c, a }) => c && a)
    .sort((a, b) => a.a.elapsed_ms - b.a.elapsed_ms);
  let note =
    "Enable alternative execution to compare the choice with actual measured paths.";
  if (eligible.length > 1) {
    const best = eligible[0];
    note =
      best.key === selectedKey
        ? "Chosen path was fastest in this run."
        : `${best.c.plan} ${detailName(best.c)} was faster in this run. Chosen path took ${fmt(r.selected_result.elapsed_ms / Math.max(0.000001, best.a.elapsed_ms))}× as long.`;
  }
  if (state.applied.kind === "semantic" && r.query.mode === "exact")
    note +=
      " HNSW and partially probed IVF are excluded. Exhaustive unquantized IVF is eligible when its exactness conditions hold.";
  if (
    state.applied.kind === "semantic" &&
    !r.selected_result.complete &&
    r.selected_result.recall_vs_exact != null
  )
    note += ` This query recovered ${fmt(r.selected_result.recall_vs_exact * 100)}% of the exact top-k neighbors. A calibrated mean-recall target does not bound this query's recall.`;
  if (state.applied.kind === "hybrid")
    note +=
      " Semantic decisions are frozen cache reads, not live LLM calls. Unknown configurations are excluded.";
  $("winner-note").textContent = note;
  const vector = state.applied.kind === "semantic";
  const columns = vector
    ? [
        ["vector_build_rows", "Subset rows"],
        ["vector_comparisons", "Exact distances"],
        ["postings", "Metadata postings"],
        ["fetches", "Metadata fetches"],
        ["bytes_read", "Payload bytes"],
      ]
    : [
        ["scanned", "Rows visited"],
        ["postings", "Posting entries"],
        ["fetches", "Full fetches"],
        ["semantic_decisions", "Policy reads"],
        ["sorted_rows", "Top-k input"],
        ["bytes_read", "Payload bytes"],
      ];
  $("work-table").innerHTML =
    `<table><caption>Observed counters for this execution</caption><thead><tr><th scope="col">Path</th>${columns.map(([, name]) => `<th class="number" scope="col">${esc(name)}</th>`).join("")}${vector ? '<th class="number" scope="col">Recall vs exact</th>' : ""}</tr></thead><tbody>${Object.entries(
      r.actual,
    )
      .map(
        ([key, a]) =>
          `<tr><td>${esc(key)}</td>${columns.map(([field]) => `<td class="number">${field === "vector_comparisons" && a.distance_work_measured === false ? "Unmeasured" : fmt(a.work[field] || 0, 0)}</td>`).join("")}${vector ? `<td class="number">${a.recall_vs_exact != null ? `${fmt(a.recall_vs_exact * 100)}%` : "Not compared"}</td>` : ""}</tr>`,
      )
      .join("")}</tbody></table>`;
}
function renderHistogram(r, q) {
  const bins = r.rank_histogram || [];
  $("distribution").hidden = !bins.length;
  if (!bins.length) return;
  const field = q.filters.modality ? "modality" : Object.keys(q.filters)[0];
  $("histogram-description").textContent = field
    ? `Each bar is a descending score block. Blue shows the marginal count for ${field} = ${q.filters[field]}; other filters and conflict exclusion are not combined here.`
    : "Each bar is a descending score block. No metadata filter is applied; blue shows all stored observations before conflict exclusion.";
  const max = Math.max(1, ...bins.map((b) => b.n));
  $("histogram").innerHTML =
    `<svg viewBox="0 0 ${bins.length * 10} 90" preserveAspectRatio="none" role="img" aria-label="Distribution of stored metadata matches from highest to lowest score">${bins
      .map((b, i) => {
        const matches = field ? b.matches[field] || 0 : b.n;
        return `<g><title>Block ${i + 1}: ${matches} metadata matches of ${b.n} observations</title><rect class="bin" x="${i * 10}" y="${88 - (82 * b.n) / max}" width="8" height="${(82 * b.n) / max}"/><rect class="match" x="${i * 10}" y="${88 - (82 * matches) / max}" width="8" height="${(82 * matches) / max}"/></g>`;
      })
      .join("")}</svg>`;
  $("distribution-lesson").textContent =
    `Matches near the scan's starting end allow an earlier stop.${q.direction === "lower" ? " This query walks from the low-score end." : ""} The planner estimates joint selectivity from marginal counts within blocks, so correlated filters can still cause errors.`;
}
function sourceLink(paperId, label = "Open source paper") {
  const p = state.catalog.papers.find((p) => p.paper_id === paperId);
  return p?.abstract_url?.startsWith("https://")
    ? `<a href="${esc(p.abstract_url)}" target="_blank" rel="noopener noreferrer">${esc(label)} ↗</a>`
    : "";
}
function paperTitle(id) {
  return state.catalog.papers.find((p) => p.paper_id === id)?.title || id;
}
function renderEvidence(r) {
  if (state.applied.kind === "source_table") {
    renderSourceCells(r);
    return;
  }
  const semantic = state.applied.kind === "semantic";
  const n = r.evidence.length;
  $("result-count").textContent =
    `${n} ${semantic ? "chunks" : "claims"} returned`;
  const q = state.applied.kind === "hybrid" ? r.query.numerical : r.query;
  let note = "";
  if (q.operation === "difference") note = "Source samples for the two operands. Counts include all matching claims.";
  if (!semantic && q.operation === "aggregate")
    note = n ? "Source for the reported extreme value." : "Calculated over qualifying claims; individual records are not loaded for this aggregate.";
  $("evidence-note").textContent = note;
  $("evidence-note").hidden = !note;
  if (!n) {
    $("evidence").innerHTML =
      q.operation === "aggregate" ? "" : '<p class="help">Try a broader condition or another study.</p>';
    return;
  }
  $("evidence").innerHTML = r.evidence
    .map((item, i) => {
      if (semantic) {
        const score = r.selected_result.hits[i].score;
        const pages = [
          ...new Set((item.provenance || []).map((p) => p.page_no)),
        ].join(", ");
        return `<details class="evidence-item"><summary><span class="rank">${i + 1}</span><span class="evidence-heading">${esc(paperTitle(item.paper_id))}<small>${esc(item.label || "Text")} · page ${esc(pages || "unknown")}</small></span><span class="score">${fmt(score, 4)} cosine</span></summary><div class="evidence-body"><blockquote>${esc(item.content)}</blockquote><details class="evidence-metadata"><summary>Record details</summary><dl><dt>Passage ID</dt><dd>${esc(item.id)}</dd><dt>Representation</dt><dd>${esc(item.representation)}</dd><dt>Source SHA-256</dt><dd>${esc(item.source_sha256)}</dd><dt>Extraction generation</dt><dd>${esc(item.extraction_run)}</dd></dl></details>${sourceLink(item.paper_id)}</div></details>`;
      }
      const { observation: o, configuration: c, source: s } = item;
      const name = evidenceName(item);
      const sourceStatus =
        state.applied.dataset === "mock"
          ? "Synthetic data"
          : state.applied.dataset === "automatic"
            ? "Automatic extraction"
            : "Audited fixture";
      const crop = s.crop
        ? `/api/crop?dataset=${encodeURIComponent(state.applied.dataset)}&id=${encodeURIComponent(o.id)}`
        : null;
      return `<details class="evidence-item"><summary><span class="rank">${i + 1}</span><span class="evidence-heading">${esc(name)}<small>${esc(sourceStatus)}${s.page == null ? "" : ` · page ${esc(s.page)}`}${o.conflict ? " · conflicting report" : ""}</small></span><span class="score">${fmt(o.value, 6)} ${esc(unitLabel(o.unit))}</span></summary><div class="evidence-body"><p>${esc(c.description || c.method_text || c.name || "No configuration description is stored.")}</p>${crop ? `<img class="source-crop" loading="lazy" src="${crop}" alt="Source table crop for ${esc(name)}">` : ""}<details class="evidence-metadata"><summary>Record details</summary><dl><dt>Observation ID</dt><dd>${esc(o.id)}</dd><dt>Extraction status</dt><dd>${esc(o.annotation_status)}</dd><dt>Printed source value</dt><dd>${esc(o.raw_value)} ${esc(o.raw_unit)} × ${esc(o.normalization_factor)} → ${fmt(o.value, 6)} ${esc(o.unit)}</dd><dt>Source / location</dt><dd>${esc(s.source_kind || s.kind || "Stored evidence")} · page ${esc(s.page ?? "not available")}${s.regime ? ` · ${esc(s.regime)}` : ""}</dd><dt>Result identity</dt><dd>${esc(o.result_identity || "Unresolved")} · ${esc(o.result_identity_status)}</dd><dt>Conflict group</dt><dd>${esc(o.conflict_group || "None recorded")}</dd><dt>Modality / agent type</dt><dd>${esc(o.modality || "Unknown")} / ${esc(o.agent_kind)}</dd></dl></details>${sourceLink(o.paper_id)}${renderMethodLink(item.method_link)}</div></details>`;
    })
    .join("");
}
function renderMethodLink(link) {
  if (!link) return "";
  const label = link.decision === "true" ? "Supports decomposed control" : link.decision === "false" ? "Contradicts decomposed control" : "Method remains unresolved";
  const papers = [...new Set((link.source_links || []).map(source => source.paper_id))];
  return `<details class="evidence-metadata"><summary>Method evidence · ${esc(label)}</summary><p>${esc(link.reason)}</p>${link.quote ? `<blockquote>${esc(link.quote)}</blockquote>` : ""}${link.attribution_quote && !(link.quote || "").includes(link.attribution_quote) ? `<p class="help">Method attribution</p><blockquote>${esc(link.attribution_quote)}</blockquote>` : ""}${papers.map(paper => sourceLink(paper, "Method source: " + paperTitle(paper).split(":")[0])).join(" ")}<p class="help">${esc(link.qualification)}</p></details>`;
}

async function init() {
  try {
    state.catalog = await api("/api/catalog");
    $("controls").disabled = false;
    $("connection").textContent = "Engine ready";
    $("connection").classList.add("ready");
    const c = state.catalog;
    $("corpus-note").textContent = `${fmt(c.papers.length, 0)} papers indexed`;
    $("footer-detail").textContent =
      `${fmt(c.papers.length, 0)} papers · ${fmt(c.vector_index?.count || 0, 0)} text chunks · ${fmt(c.datasets.mock?.manifest.rows || 0, 0)} mock observations. ${c.vector_index?.model || "No embedding index"}, ${c.vector_index?.dimension || "?"} dimensions. Raw detections: ${fmt(c.extraction.tables, 0)} tables, ${fmt(c.extraction.pictures, 0)} pictures. Detection counts do not establish accuracy.`;
    $("paper").innerHTML += [...c.papers]
      .sort((a, b) => (a.title || "").localeCompare(b.title || ""))
      .map((p) => option(p.paper_id, p.title || p.paper_id))
      .join("");
    $("plan-library").innerHTML = Object.entries(c.plans)
      .map(
        ([id, p]) =>
          `<div class="library-row"><strong>${esc(id)}</strong><div>${esc(names[id])}<br><small>${esc(p.kind)} · ${p.exact ? "Exact" : id === "P08" ? "Exact / approximate" : "Approximate"}</small></div><p>${esc(lessons[id])}${id === "P11" || id === "P12" ? " Eligible only after a matching entry exists; cold population costs and amortization are measured separately." : ""}</p></div>`,
      )
      .join("");
    datasetOptions();
    if (c.datasets.mock?.groups.some((g) => g.scope_id === "mock-1")) {
      scopeOptions("comparison:mock-1");
      $("modality").value = "vision";
    }
    $("natural-controls").disabled = false;
    renderExamples();
    status("");
  } catch (error) {
    $("connection").textContent = "Engine unavailable";
    $("error").textContent =
      `Could not load the local engine: ${error.message}. Start evidence serve, then refresh this page.`;
    $("error").hidden = false;
    status("No execution results are available.");
  }
}
$("query-form").addEventListener("submit", (event) => {
  event.preventDefault();
  runQuery();
});
$("dataset").addEventListener("change", () => scopeOptions());
$("scope").addEventListener("change", metricOptions);
$("metric").addEventListener("change", metricChanged);
$("operation").addEventListener("change", operationChanged);
$("contract").addEventListener("change", contractChanged);
$("k").addEventListener("input", contractChanged);
$("query-form").addEventListener("input", () => {
  if (!state.busy)
    status("Query changed. Run it to refresh the applied results.", true);
});
$("query-form").addEventListener("change", () => {
  if (!state.busy)
    status("Query changed. Run it to refresh the applied results.", true);
});
for (const tab of document.querySelectorAll("[role=tab][data-kind]")) {
  tab.addEventListener("click", () => {
    if (tab.dataset.kind !== state.kind) kindChanged(tab.dataset.kind);
  });
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const tabs = [...document.querySelectorAll("[role=tab][data-kind]")];
    const index = tabs.indexOf(tab);
    const target =
      event.key === "Home"
        ? 0
        : event.key === "End"
          ? tabs.length - 1
          : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) %
            tabs.length;
    tabs[target].focus();
    tabs[target].click();
  });
}
for (const button of document.querySelectorAll("[data-example]"))
  button.addEventListener("click", () => {
    if (!state.catalog.datasets.mock) return;
    $("dataset").value = "mock";
    scopeOptions(
      button.dataset.example === "bottom"
        ? "comparison:mock-1"
        : "comparison:mock-0",
    );
    $("metric").value = "success";
    metricChanged();
    $("modality").value = button.dataset.example === "broad" ? "" : "vision";
    $("agent").value = "machine";
    $("k").value = 5;
    $("direction").value = "higher";
    $("operation").value = button.dataset.example === "broad" ? "mean" : "topk";
    $("conflicts").checked = false;
    operationChanged();
    runQuery();
  });
$("download").addEventListener("click", () => {
  if (!state.result) return;
  const blob = new Blob(
    [JSON.stringify({ applied: state.applied, ...state.result }, null, 2)],
    { type: "application/json" },
  );
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "evidence-planner-execution.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

const examples = [
  {
    kind: "numerical",
    label: "Compare results",
    question: "What is the best success rate reported in the WebArena paper?",
  },
  {
    kind: "semantic",
    label: "Explore papers",
    question:
      "Find papers about hierarchical planning and reusable browser skills.",
  },
  {
    kind: "hybrid",
    label: "Combine conditions",
    question:
      "In the rare-bottom mock study, which 5 vision agents using hierarchical planning have the highest success rate?",
  },
  {
    kind: "numerical",
    label: "Compare websites",
    question: "Which website is Agent-E least successful on?",
  },
  {
    kind: "numerical",
    label: "Selective mock study",
    question:
      "Show the 5 highest success rates in the rare-bottom mock study for vision agents.",
  },
  {
    kind: "numerical",
    label: "Broad mock study",
    question:
      "What is the average success rate in the frequent-top mock study?",
  },
  {
    kind: "numerical",
    label: "Value range",
    question: "Find success rates between 20 and 60 percent in the frequent-top mock study.",
  },
  {
    kind: "numerical",
    label: "Value threshold",
    question: "How many success rates are above 10 percent in the WebArena paper?",
  },
  {
    kind: "numerical",
    label: "Difference",
    question: "What is the difference between the highest and lowest success rates in the WebArena paper?",
  },
  {
    kind: "numerical",
    label: "Maximum with source proof",
    question: "What is the maximum success rate in the WebArena paper?",
  },
  {
    kind: "numerical",
    label: "Minimum with source proof",
    question: "What is the minimum success rate in the Agent-E paper?",
  },
  {
    kind: "numerical",
    label: "Real-paper results",
    question: "Show the 3 lowest success rates in the Agent-E paper.",
  },
  {
    kind: "numerical",
    label: "Plan crossover",
    question:
      "Show the 5 highest success rates in the frequent-top mock study for vision agents.",
  },
  {
    kind: "semantic",
    label: "Method descriptions",
    question: "Find 5 passages about browser agent memory.",
  },
  {
    kind: "semantic",
    label: "Visual navigation",
    question: "Find papers about visual grounding and screenshot navigation.",
  },
  {
    kind: "semantic",
    label: "Paper-specific search",
    question:
      "Find 3 passages in the Agent-E paper about planning and execution.",
  },
  {
    kind: "hybrid",
    label: "Plan crossover",
    question:
      "In the frequent-top mock study, which 5 vision agents using hierarchical planning have the highest success rate?",
  },
  {
    kind: "hybrid",
    label: "Real-source policy",
    question:
      "In the SteP paper, which 3 agents using hierarchical planning have the highest success rate?",
  },
  {
    kind: "hybrid",
    label: "Linked method sources",
    question: "From the automatic extraction of SteP, which 3 agents using hierarchical planning have the highest success rate?",
  },
];
function renderExamples() {
  const filtered = examples
    .map((example, index) => ({ ...example, index }))
    .filter((e) => state.category === "all" || e.kind === state.category);
  const markup = (e) =>
    `<button type="button" class="question-example" data-question-index="${e.index}"><span class="example-kind">${esc(e.label)}</span><span>${esc(e.question)}</span><span class="example-arrow" aria-hidden="true">↗</span></button>`;
  $("suggested-questions").innerHTML = filtered
    .slice(0, 3)
    .map(markup)
    .join("");
  const extras = filtered.slice(3);
  $("extra-questions").innerHTML = extras.map(markup).join("");
  $("more-questions").open = false;
  $("more-questions").hidden = extras.length === 0;
  for (const button of document.querySelectorAll("[data-question-index]"))
    button.addEventListener("click", () => {
      $("natural-question").value =
        examples[Number(button.dataset.questionIndex)].question;
      $("clarification").hidden = true;
      runNatural();
    });
}
function synchronizeControls(intent) {
  kindChanged(intent.kind, false);
  const request = intent.request;
  const q = intent.kind === "hybrid" ? request.query.numerical : request.query;
  if (intent.kind === "semantic") {
    $("question").value = intent.question;
    $("paper").value = q.filters.paper_id || "";
    $("contract").value = q.mode;
  } else {
    $("dataset").value = request.dataset;
    scopeOptions(
      `${q.comparison_scope ? "comparison" : "reporting"}:${q.comparison_scope || q.reporting_group}`,
    );
    $("metric").value = q.metric_id;
    metricChanged();
    $("modality").value = q.filters.modality || "";
    $("agent").value = q.filters.agent_kind || "";
    $("direction").value = q.direction;
    $("operation").value = q.operation === "aggregate" ? q.aggregate : "topk";
    $("conflicts").checked = q.include_conflicts;
  }
  $("k").value = q.k;
  operationChanged();
  contractChanged();
}
async function runNatural(scopeChoice = null) {
  if (state.busy || !state.catalog || !$("language-form").reportValidity())
    return;
  const question = $("natural-question").value.trim();
  if (!question) return;
  $("error").hidden = true;
  $("clarification").hidden = true;
  busy(true);
  status("Understanding the question and checking the available evidence…");
  let interpreted = false;
  try {
    const intent = await api("/api/interpret", {
      question,
      scope_choice: scopeChoice,
    });
    interpreted = true;
    if ((intent.kind === "semantic" || intent.kind === "clarify") && state.catalog.mixed_evidence_answering && !scopeChoice) {
      await runMixedAnswer(question);
      return;
    }
    if (intent.kind === "clarify") {
      $("clarification-question").textContent = intent.clarification;
      const choices = intent.choices || [];
      const choiceMarkup = (c) =>
        `<button type="button" class="secondary" data-scope-choice="${esc(c.id)}">${esc(c.label)}</button>`;
      const mixedButton = state.catalog.mixed_evidence_answering
        ? `<div style="margin-top:0.75rem;"><button type="button" class="primary" id="btn-mixed-answer">Search source evidence <span aria-hidden="true">→</span></button></div>`
        : "";
      $("scope-choices").innerHTML =
        choices.slice(0, 3).map(choiceMarkup).join("") +
        (choices.length > 3
          ? `<details><summary>More studies</summary>${choices.slice(3).map(choiceMarkup).join("")}</details>`
          : "") +
        mixedButton;
      for (const button of document.querySelectorAll("[data-scope-choice]"))
        button.addEventListener("click", () =>
          runNatural(button.dataset.scopeChoice),
        );
      if ($("btn-mixed-answer")) {
        $("btn-mixed-answer").addEventListener("click", () => runMixedAnswer(question));
      }
      $("clarification").hidden = false;
      status(
        "One detail is needed before this query can run. Previous results, if any, remain below.",
      );
      return;
    }
    if (intent.kind === "source_table") {
      await runSourceTable(intent);
      return;
    }
    synchronizeControls(intent);
    state.interpretation = intent;
    state.appliedAnswer = null;
    busy(false);
    await runQuery(intent.request, intent);
  } catch (error) {
    if (!interpreted && state.catalog.mixed_evidence_answering) {
      await runMixedAnswer(question);
      return;
    }
    $("error").textContent =
      error.message ||
      "This question could not be interpreted. Try rephrasing it.";
    $("error").hidden = false;
    status(
      "The question did not execute. Previous successful results remain below.",
    );
  } finally {
    busy(false);
  }
}
function evidenceName(item) {
  const c = item.configuration;
  const methods = (c.source_axes || []).filter((a) => a.role === "method");
  const variant = (c.source_axes || []).find((a) => a.role === "configuration");
  if (methods.length)
    return (
      methods.map((a) => a.text).join("; ") +
      (variant ? ` · ${variant.header}: ${variant.text}` : "")
    );
  return (
    c.name ||
    c.method_name ||
    c.raw_configuration_label ||
    (item.method?.name
      ? `${item.method.name}${c.base_model ? " · " + c.base_model : ""}`
      : c.id)
  );
}
function renderAnswer(r) {
  const q = state.applied.kind === "hybrid" ? r.query.numerical : r.query;
  $("applied-question").textContent = state.applied.question
    ? `You asked: “${state.applied.question}”`
    : "Structured query execution";
  if (state.appliedAnswer) {
    const a = state.appliedAnswer;
    $("grounded-answer-card").innerHTML = `
      <h3>${a.insufficient ? '<span class="tag-refusal">Evidence limited</span>' : ''}Findings</h3>
      <p>${esc(a.answer)}</p>
      <div class="citations">
        <strong>Cited Sources:</strong> ${a.source_ids.length ? a.source_ids.map(id => `<code>[${esc(id)}]</code>`).join(", ") : "None cited"}
        · <small>${fmt(a.elapsed_ms || 0, 1)} ms using ${esc(a.model || "qwen")}</small>
      </div>
    `;
    $("grounded-answer-card").hidden = false;
  } else {
    $("grounded-answer-card").hidden = true;
  }
  let title, description;
  if (state.applied.kind === "source_table") {
    const s = r.selected_result;
    title = q.operation === "difference"
      ? s.answer.arithmetic_status === "defined"
        ? `${s.answer.decimal_value} ${unitLabel(s.answer.unit)}`
        : "Difference is undefined"
      : `${s.rows.length} source ${s.rows.length === 1 ? "row" : "rows"}${q.operation === "rank" && q.rank_axis === "columns" ? ` · ${s.columns.length} ranked columns` : ""}`;
    description = "Source conditions and units are preserved. Extraction completeness is unverified.";
    if (q.operation === "rank" && s.rows.length === 1 && s.columns.length === 1) {
      const column = s.columns[0], row = s.rows[0];
      const claims = row.cells[column.id].claims;
      if (claims.length === 1) {
        title = `${q.rank_axis === "columns" ? column.header + ": " : ""}${claims[0].raw_value} ${unitLabel(claims[0].unit)}`;
        description = row.row.source_axes.map(a => `${a.header}: ${a.text}`).join(" · ") + ".";
      }
    }
    if (s.missing_rank_rows.length || s.missing_rank_columns.length)
      description += " Some rows or columns lack a stored ranking measurement.";
  } else if (state.applied.kind === "semantic") {
    title = `${r.evidence.length} matching passages`;
    description =
      "Ranked by text similarity; scientific claims are unverified.";
  } else if (q.operation === "difference") {
    const s = r.selected_result;
    title = s.arithmetic_status === "defined"
      ? `Difference: ${s.value == null ? s.decimal_value : fmt(s.value, 6)} ${unitLabel(s.unit)}`
      : "Difference is undefined";
    description = s.arithmetic_status === "undefined_zero_reference"
      ? "The right operand is zero; relative change cannot be calculated."
      : s.arithmetic_status === "undefined_empty_operand"
        ? "One operand has no qualifying measurements."
        : q.difference_mode === "relative_percent"
          ? "100 × (left − right) / right. Both operands use the same stored study and metric."
          : "Left minus right, within one stored study and metric.";
  } else if (q.operation === "range") {
    title = `${r.evidence.length} qualifying ${r.evidence.length === 1 ? "claim" : "claims"}`;
    description = `Page ${state.pageIndex + 1}, ${q.direction === "higher" ? "highest" : "lowest"} values first.${r.selected_result.has_more ? " More matches are available." : " End of matching results."} ${state.applied.dataset === "mock" ? "Synthetic study." : "Within-source selection; source accuracy is unverified."}`;
  } else if (q.operation === "aggregate") {
    const label = {
      count: "Claim count",
      mean: "Mean",
      sum: "Sum",
      min: "Minimum",
      max: "Maximum",
    }[q.aggregate];
    title = `${label}: ${fmt(r.selected_result.value, 6)}${q.aggregate === "count" ? " claims" : " " + unitLabel(state.applied.group.unit || "")}`;
    description = `Calculated over stored qualifying claims in ${state.applied.group.scope_label || state.applied.group.title || state.applied.group.scope_id}.`;
  } else if (r.evidence.length) {
    const first = r.evidence[0];
    title = r.evidence.length === 1
      ? `${evidenceName(first)} · ${fmt(first.observation.value, 6)} ${unitLabel(first.observation.unit)}`
      : `${r.evidence.length} results · ${q.direction === "higher" ? "highest" : "lowest"} first`;
    description = `${q.direction === "higher" ? "Highest" : "Lowest"} qualifying value. ${state.applied.dataset === "mock" ? "Synthetic study." : "Within-source ranking; cross-paper comparability is unverified."}${state.applied.kind === "hybrid" && r.query.distinct_configurations ? " One result per configuration." : ""}`;
  } else {
    title = "No matching claims found";
    description =
      "Try a broader condition or a different study. Unknown semantic labels remain excluded.";
  }
  if (state.applied.group?.unit === "source_scale_unresolved")
    description +=
      " The source scale is unresolved; no percentage conversion was applied.";
  $("answer-title").textContent = title;
  $("answer-description").textContent = description;
  const i = state.applied.interpretation;
  $("interpretation-note").textContent = i
    ? `Interpreted as: ${i.summary} · ${ms(i.interpretation_ms)} interpretation${i.inference ? " using " + i.inference.model + (i.inference.replayed ? " (cached response)" : "") : " using the bounded language parser"}.`
    : "Executed directly from the structured query controls.";
}

function renderArithmetic(r) {
  const s = r.selected_result;
  $("arithmetic").hidden = !s.operands;
  if (!s.operands) return;
  $("arithmetic").innerHTML = s.operands.map((operand, i) =>
    `<div><span>${i ? "Right" : "Left"} · ${esc(operand.aggregate)}</span><strong>${esc(operand.decimal_value ?? "Undefined")}</strong><small>${fmt(operand.count, 0)} qualifying ${operand.count === 1 ? "claim" : "claims"}</small></div>`
  ).join('<span class="subtract" aria-hidden="true">−</span>');
}

$("previous-page").addEventListener("click", () => {
  if (state.busy || state.pageIndex === 0) return;
  runQuery(state.pages[state.pageIndex - 1], state.applied.interpretation, state.pageIndex - 1);
});
$("next-page").addEventListener("click", () => {
  if (state.busy || !state.result?.selected_result.next_cursor) return;
  const request = structuredClone(state.pages[state.pageIndex]);
  request.query.after = state.result.selected_result.next_cursor;
  runQuery(request, state.applied.interpretation, state.pageIndex + 1);
});

function resultView(view, focus = false) {
  for (const tab of document.querySelectorAll("[data-result-view]")) {
    const selected = tab.dataset.resultView === view;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    $(tab.getAttribute("aria-controls")).hidden = !selected;
    if (selected && focus) tab.focus();
  }
}
const resultTabs = [...document.querySelectorAll("[data-result-view]")];
for (const tab of resultTabs) {
  tab.addEventListener("click", () => resultView(tab.dataset.resultView));
  tab.addEventListener("keydown", (event) => {
    const index = resultTabs.indexOf(tab);
    const destination = {
      ArrowRight: (index + 1) % resultTabs.length,
      ArrowLeft: (index + resultTabs.length - 1) % resultTabs.length,
      Home: 0,
      End: resultTabs.length - 1,
    }[event.key];
    if (destination === undefined) return;
    event.preventDefault();
    resultView(resultTabs[destination].dataset.resultView, true);
  });
}
$("plan-shortcut").addEventListener("click", () => resultView("planner", true));
$("language-form").addEventListener("submit", (event) => {
  event.preventDefault();
  runNatural();
});
$("natural-question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
    event.preventDefault();
    runNatural();
  }
});
$("natural-question").addEventListener("input", () => {
  if (!state.busy) {
    $("clarification").hidden = true;
    status("Question changed. Ask it to refresh the applied results.", true);
  }
});
for (const button of document.querySelectorAll("[data-category]"))
  button.addEventListener("click", () => {
    state.category = button.dataset.category;
    for (const item of document.querySelectorAll("[data-category]"))
      item.setAttribute("aria-pressed", item === button);
    renderExamples();
  });

init();

async function runSourceTable(intent) {
  status("Planning source column access and row joins…");
  try {
    const request = {...intent.request, all_plans: $("compare").checked};
    const result = await api("/api/table-run", request);
    state.result = result;
    state.applied = {dataset: "automatic", kind: "source_table", question: intent.question,
      interpretation: intent, compared: request.all_plans,
      group: {metric_name: "Source table columns", unit: result.selected_result.columns[0]?.unit}};
    state.pages = [];
    state.pageIndex = 0;
    render(result);
    $("example-browser").open = false;
    $("advanced-query").open = false;
    status(`Query complete. ${Object.keys(result.actual).length} execution paths measured.`);
    $("answer-title").focus({preventScroll:true});
    document.querySelector(".answer-overview").scrollIntoView({behavior:"auto",block:"start"});
  } finally {
    busy(false);
  }
}

function renderSourceCells(r) {
  const s = r.selected_result;
  $("result-count").textContent = `${s.rows.length} ${s.rows.length === 1 ? "row" : "rows"}`;
  $("evidence-note").textContent = s.has_more_rows ? "Showing the selected row limit. Name fewer rows to narrow the result." : "Open a value to inspect its source.";
  $("evidence-note").hidden = false;
  const label = (row) => row.source_axes?.length
    ? row.source_axes.map(a => a.header === "unlabeled_source_axis" ? a.text : `${a.header}: ${a.text}`).join(" · ")
    : row.label;
  const value = (cell) => {
    if (cell.status === "missing_stored_claim") return '<span class="help">Not extracted</span>';
    return `<details><summary>${cell.claims.length === 1 ? esc(fmt(cell.claims[0].value,6)) : `${cell.claims.length} claims`}</summary>${cell.claims.map(o => {
      const source = r.source_evidence[o.id];
      return `<div class="help"><p>Printed: ${esc(o.raw_value)} ${esc(unitLabel(o.raw_unit))}${source?.uncertainty_raw ? ` · uncertainty ${esc(source.uncertainty_raw)}` : ""}</p>${source?.crop ? `<a href="/api/crop?dataset=automatic&id=${encodeURIComponent(o.id)}" target="_blank" rel="noopener noreferrer">View source crop ↗</a> · ` : ""}${sourceLink(o.paper_id)}</div>`;
    }).join("")}</details>`;
  };
  $("evidence").innerHTML = s.rows.length ? `<div class="table-scroll"><table><caption>Stored source measurements</caption><thead><tr><th scope="col">Configuration</th>${s.columns.map(c => `<th scope="col">${esc(c.header)}<small> ${esc(unitLabel(c.unit))}</small><details><summary>Condition</summary><span class="help">${esc((c.context_axes || []).map(a => `${a.header}: ${a.text}`).join(" · ") || "No additional condition recorded" )}</span></details></th>`).join("")}</tr></thead><tbody>${s.rows.map(row => `<tr><th scope="row">${esc(label(row.row))}</th>${s.columns.map(c => `<td>${value(row.cells[c.id])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : '<p class="help">No stored rows match these conditions.</p>';
}

async function runMixedAnswer(question) {
  $("error").hidden = true;
  $("clarification").hidden = true;
  busy(true);
  status("Searching text, tables, and figures and synthesizing cited answer…");
  try {
    const ans = await api("/api/answer", { question });
    state.applied = {
      dataset: "automatic",
      kind: "mixed_answer",
      question,
      answer: ans,
    };
    state.result = ans;
    state.appliedAnswer = null;
    renderMixedAnswer(ans);
    status(ans.validation?.accepted ? "Answer checked against retrieved sources." : "The retrieved evidence did not support a complete answer.");
  } catch (error) {
    $("error").textContent = error.message || "Failed to synthesize answer.";
    $("error").hidden = false;
    status("Failed to synthesize answer.");
  } finally {
    busy(false);
  }
}

function answerMarkup(text) {
  const safe = esc(text).replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/`([^`]+)`/g, "<code>$1</code>");
  return safe.split(/\n\n+/).map(p => `<p>${p.replace(/\n/g, "<br>")}</p>`).join("");
}

function measurementMarkup(facts) {
  const seen = new Set();
  const rows = facts.filter(f => { const key = JSON.stringify([f.metric,f.condition,f.value,f.unit,f.source_id]); if (seen.has(key)) return false; seen.add(key); return true; });
  if (!rows.length) return "";
  return `<div class="table-scroll"><table class="answer-measurements"><caption>Reported measurements</caption><thead><tr><th>Metric</th><th>Condition</th><th>Value</th><th>Source</th></tr></thead><tbody>${rows.map(f => `<tr><th scope="row">${esc(f.metric || "Measurement")}</th><td>${esc(f.condition)}</td><td>${esc(f.value)} ${esc(f.unit === "percent" ? "%" : f.unit)}</td><td><a href="#evidence-${esc(f.source_id)}">View</a></td></tr>`).join("")}</tbody></table></div>`;
}

function renderMixedAnswer(ans) {
  $("applied-question").textContent = `You asked: “${ans.question}”`;
  $("answer-title").textContent = ans.insufficient ? "Not enough source support" : "Answer";
  $("answer-description").textContent = "Source quotes checked in code; support reviewed by a separate model call.";
  $("welcome").hidden = true;
  $("page-actions").hidden = true;
  $("distribution").hidden = true;
  $("embedding-note").hidden = true;
  $("result-contract").classList.remove("exact");
  $("raw").textContent = JSON.stringify(ans, null, 2);
  $("interpretation-note").textContent = ans.qualification;
  renderMixedTrace(ans);
  $("result-contract").textContent = ans.insufficient ? "Evidence limited" : "Sources checked";
  $("plan-shortcut").textContent = `Multi-Collection (${ans.retrieval?.units_retrieved || 0} units, ${ans.retrieval?.texts_retrieved || 0} chunks)`;

  const card = $("grounded-answer-card");
  card.innerHTML = `
    ${answerMarkup(ans.answer.replace(/\n\nReported measurements:\n[\s\S]*?(?=\n\n|$)/, ""))}
    ${measurementMarkup(ans.numerical_findings || [])}
    <div class="citations">
      <strong>Cited Sources:</strong> ${ans.source_ids.length ? ans.source_ids.map(id => `<a href="#evidence-${esc(id)}">[${esc(id)}]</a>`).join(", ") : "None cited"}
      · <small>${fmt((ans.elapsed_ms || 0) / 1000, 1)} s using ${esc(ans.model || "qwen")}</small>
    </div>
  `;
  card.hidden = false;
  $("arithmetic").hidden = true;

  const cited = new Set(ans.source_ids || []);
  const items = [...(ans.evidence || [])].sort((a,b) => Number(cited.has(b.id)) - Number(cited.has(a.id)) || Number(b.kind !== "text") - Number(a.kind !== "text"));
  $("result-count").textContent = `${items.length} items`;
  $("evidence-note").textContent = "Retrieved paper text chunks, table grids, and figures.";
  $("evidence").innerHTML = items.map((item, i) => {
    const isUnit = item.kind === "table" || item.kind === "figure";
    const title = isUnit ? (item.printed_label || `${item.kind.toUpperCase()} (${item.id})`) : `Text Chunk [${item.id}]`;
    const cropImg = isUnit && item.crop ? `<img class="source-crop" loading="lazy" src="/api/crop?dataset=unit&id=${encodeURIComponent(item.id)}" alt="Crop for ${esc(title)}">` : "";
    const bodyContent = isUnit ? (item.body || item.visual_reading || "") : (item.content || "");
    return `
      <details class="evidence-item" id="evidence-${esc(item.id)}" ${i === 0 ? "open" : ""}>
        <summary>
          <span class="rank">${i + 1}</span>
          <span class="evidence-heading">${esc(title)}<small>${esc(item.paper_id)}${item.page != null ? ` · page ${item.page}` : ""}</small></span>
          <span class="tag">${esc(item.kind)}</span>
        </summary>
        <div class="evidence-body">
          ${cropImg}
          ${isUnit ? `<details><summary>Extracted text</summary><pre class="source-transcription">${esc(bodyContent)}</pre></details>` : `<p>${esc(bodyContent)}</p>`}
          ${sourceLink(item.paper_id)}
        </div>
      </details>
    `;
  }).join("");

  $("results").hidden = false;
  resultView("answer");
}


function renderMixedTrace(ans) {
  const traces = ans.retrieval?.trace || [];
  const selected = [...new Set(traces.map(t => t.selected))];
  $("query-context").textContent = "This answer's retrieval execution";
  $("exactness").textContent = "Exact vector retrieval; answer support reviewed separately";
  $("decision-title").textContent = selected.length ? selected.join(" + ") : "No retrieval trace";
  $("decision-reason").textContent = "Each collection chooses the lowest estimated cost among eligible exact paths. Approximate paths are excluded.";
  $("pipeline").innerHTML = ["Resolve paper scope", "Choose exact access paths", "Read text, tables and figures", "Check source support"].map(x => `<li>${esc(x)}</li>`).join("");
  $("timing").textContent = `${fmt(ans.retrieval?.retrieval_ms || 0, 1)} ms retrieval · ${fmt(ans.elapsed_ms || 0, 1)} ms total including model calls`;
  $("coverage-note").textContent = "Exact means neighbors over the stored vectors. It does not guarantee relevant retrieval, correct extraction or a correct model interpretation.";
  $("comparison-title").textContent = "Retrieval routes";
  $("comparison-note").textContent = "Estimates cover local search. Observed time is shown only for the path executed; alternatives are not run on every question.";
  $("cost-chart").innerHTML = traces.map(t => `<section class="retrieval-route"><h3>${esc(t.collection === "text" ? "Paper text" : "Tables and figures")} <small>${esc(t.filters.paper_id || "All papers")}</small></h3><table><thead><tr><th>Route</th><th>Estimate</th><th>Observed</th></tr></thead><tbody>${t.candidates.map(c => `<tr class="${c.plan === t.selected ? "selected-route" : ""}"><th scope="row">${esc(c.plan)} · ${esc(names[c.plan] || c.plan)}${c.plan === t.selected ? ' <span class="tag">Chosen</span>' : ''}</th><td>${c.estimated_ms == null ? "Uncalibrated" : ms(c.estimated_ms)}</td><td>${c.plan === t.selected ? ms(t.execution.elapsed_ms) : "Not run"}</td></tr>`).join("")}</tbody></table></section>`).join("");
  $("winner-note").textContent = ans.validation?.accepted ? "Literal source quotes passed; the support review accepted this answer." : "Support checks did not accept a complete answer. Review the source evidence or narrow the question.";
  $("work-table").innerHTML = `<pre>${esc(JSON.stringify(traces.map(t => ({collection:t.collection, filters:t.filters, plan:t.selected, work:t.execution.work})), null, 2))}</pre>`;
}
