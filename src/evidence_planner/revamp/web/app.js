"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
const tabs = [
  ["tab-results", "results"],
  ["tab-planner", "planner"],
  ["tab-details", "query-details"],
];
let lastRequest,
  startup,
  busy = false;
function tab(id, focus = false) {
  for (const [button, panel] of tabs) {
    const active = button === id;
    $(button).setAttribute("aria-selected", String(active));
    $(button).tabIndex = active ? 0 : -1;
    $(panel).hidden = !active;
  }
  if (focus) $(id).focus();
}
tabs.forEach(([button], i) => {
  $(button).onclick = () => tab(button);
  $(button).onkeydown = (event) => {
    let index;
    if (event.key === "ArrowRight") index = (i + 1) % tabs.length;
    if (event.key === "ArrowLeft") index = (i + tabs.length - 1) % tabs.length;
    if (event.key === "Home") index = 0;
    if (event.key === "End") index = tabs.length - 1;
    if (index !== undefined) {
      event.preventDefault();
      tab(tabs[index][0], true);
    }
  };
});
async function api(path, body) {
  const r = await fetch(
    path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || "Request failed");
  return data;
}
function details(title, value) {
  const d = el("details");
  d.append(
    el("summary", title),
    el(
      "pre",
      typeof value === "string" ? value : JSON.stringify(value, null, 2),
    ),
  );
  return d;
}
function source(s) {
  const line = el("div", undefined, "source");
  const a = el(s.url ? "a" : "span", s.paper);
  if (s.url) {
    a.href = s.url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
  }
  line.append(a);
  if (s.synthetic) line.append(el("span", "Fictional data"));
  if (s.page) line.append(el("span", `Page ${s.page}`));
  if (s.caption) a.title = s.caption;
  return line;
}
function compactTable(headers, rows) {
  const wrap = el("div", undefined, "table-wrap"), table = el("table");
  const head = el("thead"), tr = el("tr");
  headers.forEach((label) => { const th = el("th", label); th.scope = "col"; tr.append(th); });
  head.append(tr); table.append(head);
  const body = el("tbody");
  rows.forEach((values) => { const row = el("tr"); values.forEach((value) => row.append(el("td", value))); body.append(row); });
  table.append(body); wrap.append(table); return wrap;
}
function numberTable(numbers) {
  const wrap = el("div", undefined, "table-wrap"),
    table = el("table");
  const head = el("thead"),
    tr = el("tr");
  ["Reported row", "Column", "Value", "Unit", "Source"].forEach((h) => {
    const th = el("th", h);
    th.scope = "col";
    tr.append(th);
  });
  head.append(tr);
  table.append(head);
  const body = el("tbody");
  numbers.forEach((n) => {
    const row = el("tr");
    row.append(
      el("td", n.row),
      el("td", n.column + (n.section ? ` · ${n.section}` : "")),
      el("td", n.raw_token, "number"),
      el("td", n.unit),
    );
    const td = el("td");
    td.append(source(n.source));
    row.append(td);
    body.append(row);
  });
  table.append(body);
  wrap.append(table);
  return wrap;
}
function showResults(data) {
  const target = $("results");
  target.replaceChildren();
  const r = data.result;
  const analysis = r.analytical;
  const comparisons = (analysis?.groups || []).filter((g) => g.comparison_rows);
  if (analysis && !comparisons.length) {
    const wrap = el("div", undefined, "table-wrap"),
      table = el("table"),
      head = el("thead"),
      tr = el("tr");
    ["Group", "Computed result", "Unit", "Contributing values"].forEach((s) =>
      tr.append(el("th", s)),
    );
    head.append(tr);
    table.append(head);
    const body = el("tbody");
    analysis.groups.forEach((g) => {
      const row = el("tr");
      row.append(
        el(
          "td",
          g.keys.length
            ? g.keys.map((k) => k ?? "Unknown").join(" · ")
            : "Selected source column",
        ),
        el(
          "td",
          g.distinct_values
            ? g.distinct_values.join(", ") + ` (${g.value} distinct)`
            : (g.value ?? "Undefined"),
          "number",
        ),
        el("td", g.unit),
        el("td", String(g.contributing_count)),
      );
      body.append(row);
    });
    table.append(body);
    wrap.append(table);
    target.append(
      wrap,
      el(
        "p",
        "Descriptive calculation over the selected stored source column. Missing values are not zero; original measurements below are source witnesses.",
        "note",
      ),
      details(
        "Exact computation, membership and missing-value counts",
        analysis,
      ),
    );
  }
  comparisons.forEach((g) => {
    target.append(el("h3", "Matching source rows"),
      el("p", `${g.value} matches · ${g.contributing_count} comparable rows · ${g.unknown_count} unknown`, "note"));
    if (g.comparison_rows.length) {
      const first = g.comparison_rows[0];
      target.append(compactTable(["Row", first.left_column, "Comparison", first.right_column],
        g.comparison_rows.map((row) => [row.row, row.left, row.symbol, row.right])));
    }
    if (g.source) target.append(source(g.source));
    target.append(details("Comparison population and provenance", g.population));
  });
  if (r.measurements.length && !comparisons.length) {
    if (data.query.kind === "numerical")
      target.append(
        el(
          "p",
          "Results retain their source rows and configurations. Unresolved units stay visible; arithmetic requires established units.",
          "note",
        ),
      );
    target.append(numberTable(r.measurements.slice(0, 10)));
    if (r.measurements.length > 10) {
      const d = el("details");
      d.append(
        el("summary", `Show all ${r.measurements.length} linked measurements`),
        numberTable(r.measurements),
      );
      target.append(d);
    }
  }
  const chartFacts = r.evidence.filter((e) => e.chart_relation);
  if (chartFacts.length) {
    target.append(el("h3", "Displayed chart relationships"), compactTable(
      ["Panel", "Category", "Series", "Displayed height", "Compared with"],
      chartFacts.map(({chart_relation: c}) => [c.panel.text, c.category.text, c.left_series.text,
        ({higher: "Higher", lower: "Lower", indistinguishable: "Too close to distinguish"})[c.relation], c.right_series.text])));
    const coverage = r.evidence.filter((e) => e.chart_coverage);
    if (coverage.length) target.append(details("Chart coverage and limits", coverage.map(e => e.text).join("\n\n")));
  }
  const passages = r.evidence.filter((e) => e.id && !e.chart_relation && !e.chart_coverage);
  const additional = el("details");
  additional.append(el("summary", `Supporting passages (${passages.length})`));
  for (const [index, e] of passages.entries()) {
    const item = el("article", undefined, "evidence");
    item.append(source(e.source), el("blockquote", e.text));
    item.append(
      el(
        "p",
        Number.isFinite(e.score)
          ? `${e.kind} · similarity ${e.score.toFixed(3)}`
          : `${e.kind} · source record`,
        "note",
      ),
    );
    (chartFacts.length || index >= 3 ? additional : target).append(item);
  }
  if (additional.children.length > 1) target.append(additional);
  const sources = [
    ...(analysis?.groups || []).filter((g) => g.source).map((g) => g.source),
    ...(analysis?.groups || []).flatMap((g) => g.population?.sources || []),
    ...r.measurements.map((n) => n.source),
    ...r.evidence.filter((e) => e.source).map((e) => e.source),
  ];
  const seen = new Set();
  for (const s of sources)
    if (s.crop_url && !seen.has(s.region_id)) {
      seen.add(s.region_id);
      const d = el("details");
      d.append(el("summary", `View source · ${s.paper}, page ${s.page}`));
      const image = el("img", undefined, "crop");
      image.src = s.crop_url;
      image.alt =
        s.caption || `Original source region from ${s.paper}, page ${s.page}`;
      image.loading = "lazy";
      d.append(image);
      if (s.caption) d.append(el("p", s.caption, "note"));
      target.append(d);
    }
  if (data.query.kind === "hybrid")
    target.append(
      el(
        "p",
        "Measurements are joined through explicit document references to retrieved evidence. This is a bounded evidence set, not an exhaustive ranking across the collection.",
        "note",
      ),
    );
  target.append(details("Evidence limitations", data.qualification));
}

function showAnswer(data) {
  const area = $("answer-copy");
  area.replaceChildren();
  const answer = data.answer;
  if (!answer) return;
  if (!["grounded_candidate", "executed_facts"].includes(answer.status)) {
    area.append(el("p", (answer.limitations || []).join(" "), "note"));
    return;
  }
  answer.sentences.forEach((sentence) => {
    const p = el("p", sentence.text);
    sentence.citations.forEach((id) => {
      const s = answer.sources[id];
      const a = el("a", ` [${id}]`);
      a.href = "#results";
      a.title = s.source
        ? `${s.source.paper}, page ${s.source.page}`
        : "Database computation";
      a.onclick = () => tab("tab-results");
      p.append(a);
    });
    area.append(p);
  });
  if (answer.limitations.length)
    area.append(el("p", answer.limitations.join(" "), "note"));
  for (const coverage of data.resolution?.source_list_coverage || []) {
    if (coverage.unmatched_keys.length)
      area.append(el("p", `No exact result-table match for source names: ${coverage.unmatched_keys.join(", ")}.`, "note"));
  }
}
function showPlanner(data, target = $("planner")) {
  target.replaceChildren();
  if (data.steps?.length > 1) {
    target.append(el("h3", `${data.steps.length} database operations`));
    for (const step of data.steps) {
      const section = el("section");
      section.append(el("h3", step.label));
      const body = el("div");
      showPlanner({...data, isStep: true, steps: [], plans: step.plans, selected: step.selected,
        result: {...data.result, observed_ms: step.observed_ms, work: step.work, vector_work: step.vector_work},
        alternatives: data.alternatives.filter(a => a.step === step.step)}, body);
      section.append(body);
      target.append(section);
    }
    return;
  }
  const selected = data.plans.find((p) => p.id === data.selected);
  target.append(el("h3", "How this query ran"));
  const flow = el("div", undefined, "flow");
  [
    "Resolve question",
    "Estimate eligible paths",
    ...selected.label.split(" → "),
    "Read sources",
  ].forEach((s, i) => {
    if (i) flow.append(el("i", "→"));
    flow.append(el("span", s));
  });
  target.append(flow);
  const stats = el("div", undefined, "statline");
  [
    [
      data.result.observed_ms.toFixed(2) + " ms",
      "Selected execution + sources",
    ],
    ...(!data.isStep ? [[Math.round(data.timing.resolution_ms) + " ms", "Language resolution"],
    [Math.round(data.timing.embedding_ms) + " ms", "Query embedding"]] : []),
  ].forEach(([value, label]) => {
    const n = el("div");
    n.append(el("strong", value), el("span", label));
    stats.append(n);
  });
  target.append(stats);
  target.append(
    el("h3", "Candidate access paths"),
    el(
      "p",
      data.cost_model.unit === "milliseconds"
        ? "The lowest estimated execution time among eligible paths wins. Estimates use measured costs for this generation. Unmeasured alternatives have no observed time."
        : "The lowest estimated cost among eligible paths wins. These are initial work units; no compatible measured model is active. Unmeasured alternatives have no observed time.",
      "note",
    ),
  );
  if (data.cost_model.unit === "milliseconds") {
    const figure = el("figure", undefined, "plan-chart");
    figure.append(el("figcaption", "Execution time · estimated / measured (ms)"));
    const entries = data.plans.filter(p => p.eligible).map(p => ({
      plan: p,
      actual: p.id === data.selected ? data.result : data.alternatives.find(a => a.plan === p.id),
    }));
    const scale = Math.max(0.001, ...entries.flatMap(e => [e.plan.estimated_cost_units, e.actual?.observed_ms || 0]));
    for (const {plan: p, actual} of entries) {
      const row = el("div", undefined, "chart-row");
      row.append(el("span", p.label + (p.id === data.selected ? " · chosen" : "")));
      const bars = el("div", undefined, "chart-bars");
      for (const [value, label, cls] of [[p.estimated_cost_units, "Estimated", "estimate"], [actual?.observed_ms, "Measured", "observed"]]) {
        if (!Number.isFinite(value)) continue;
        const lane = el("div", undefined, "chart-lane");
        const bar = el("span", undefined, cls);
        bar.style.width = `${Math.max(0.5, value / scale * 100)}%`;
        lane.append(bar, el("small", `${label} ${value.toFixed(2)}`));
        bars.append(lane);
      }
      row.append(bars);
      figure.append(row);
    }
    target.append(figure);
  }
  const table = el("table"),
    h = el("tr");
  [
    "Access path",
    data.cost_model.unit === "milliseconds" ? "Estimated ms" : "Estimated work",
    "Observed",
    "Eligibility",
  ].forEach((s) => h.append(el("th", s)));
  const thead = el("thead");
  thead.append(h);
  table.append(thead);
  const body = el("tbody"),
    maximum = Math.max(...data.plans.map((p) => p.estimated_cost_units || 0));
  data.plans.forEach((p) => {
    const row = el(
      "tr",
      undefined,
      p.id === data.selected ? "selected-row" : "",
    );
    const name = el(
      "td",
      p.label + (p.id === data.selected ? " · chosen" : ""),
    );
    const cost = el(
      "td",
      p.eligible ? p.estimated_cost_units.toFixed(2) : "—",
      "cost",
    );
    if (p.eligible) {
      const bar = el("span", undefined, "costbar");
      bar.style.width = `${Math.max(2, (p.estimated_cost_units / maximum) * 100)}%`;
      cost.append(bar);
    }
    const actual =
      p.id === data.selected
        ? data.result
        : data.alternatives.find((a) => a.plan === p.id);
    row.append(
      name,
      cost,
      el("td", actual ? actual.observed_ms.toFixed(2) + " ms" : "Not run"),
      el("td", p.reason),
    );
    body.append(row);
  });
  table.append(body);
  const wrap = el("div", undefined, "table-wrap");
  wrap.append(table);
  target.append(wrap);
  const compare = el(
    "button",
    data.alternatives.length
      ? "Measure alternatives again"
      : "Measure eligible alternatives",
    "quiet",
  );
  compare.onclick = () =>
    run({ ...lastRequest, measure_alternatives: true }, "tab-planner");
  target.append(
    el(
      "p",
      "Optional comparison executes the same request through each eligible plan and checks result agreement.",
      "note",
    ),
    compare,
  );
  if (data.alternatives.length) {
    const fastest = [
      { plan: data.selected, observed_ms: data.result.observed_ms },
      ...data.alternatives,
    ].reduce((a, b) => (a.observed_ms < b.observed_ms ? a : b));
    target.append(
      el(
        "p",
        `All eligible plans returned the same records. Fastest in this single run: ${fastest.plan}. These are single-request times; cache and execution order can affect them.`,
        "note",
      ),
    );
  }
  target.append(
    details("Observed application work", {
      rocksdb: data.result.work,
      vectors: data.result.vector_work,
    }),
    details("Estimated work and assumptions", data.plans),
  );
}
function showDetails(data) {
  $("query-details").replaceChildren(
    el(
      "p",
      "The question becomes a validated request. The planner estimates eligible routes and executes one. A language model writes from the retrieved sources and computed results; source evidence stays available below.",
      "note",
    ),
    details("Resolved request", data.query),
    details("Language and embedding provenance", {
      resolution: data.resolution,
      embedding: data.embedding,
    }),
    details("Timing breakdown", data.timing),
    details("Active generation and startup", {
      id: data.generation_id,
      cost_model: data.cost_model,
      startup,
    }),
  );
}
async function run(request, activeTab = "tab-results") {
  request = { synthesize: true, ...request };
  if (busy) return;
  busy = true;
  $("submit").disabled = true;
  $("status").textContent = "Resolving the question and running the planner…";
  $("output").hidden = true;
  $("clarification").hidden = true;
  try {
    const data = await api("/api/run", request);
    lastRequest = { ...request };
    delete lastRequest.measure_alternatives;
    if (data.status !== "ok") {
      const c = $("clarification");
      c.replaceChildren(el("h2", data.message));
      const options = el("div", undefined, "options");
      (data.options || []).forEach((o) => {
        const b = el("button", o.label, "quiet");
        b.onclick = () => run({ question: request.question, choice: o.id });
        options.append(b);
      });
      c.append(options);
      c.hidden = false;
      $("status").textContent =
        "No query was executed. Refine the question or choose a source column.";
      return;
    }
    $("headline").textContent = data.headline;
    $("answer-kind").textContent =
      data.query.kind === "numerical"
        ? data.result.analytical ? "Computed from source values" : "Reported source value"
        : "Retrieved evidence";
    $("route-shortcut").textContent = `${data.selected} · See planner`;
    $("route-shortcut").onclick = () => tab("tab-planner", true);
    showAnswer(data);
    showResults(data);
    showPlanner(data);
    showDetails(data);
    tab(activeTab);
    $("output").hidden = false;
    $("more-examples").open = false;
    $("examples").hidden = true;
    $("status").textContent =
      `Completed in ${data.timing.total_ms < 1000 ? data.timing.total_ms.toFixed(1) + " ms" : (data.timing.total_ms / 1000).toFixed(2) + " s"} · ${data.selected}`;
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    busy = false;
    $("submit").disabled = false;
  }
}
$("query-form").onsubmit = (event) => {
  event.preventDefault();
  run({ question: $("question").value.trim() });
};
$("question").onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("query-form").requestSubmit();
  }
};
api("/api/catalog")
  .then((c) => {
    startup = c.startup;
    $("collection-size").textContent =
      c.synthetic ? `Mock laboratory · ${Object.keys(c.papers).length} fictional studies`
        : `Research papers · ${Object.keys(c.papers).length}-paper pilot`;
    $("store-counts").textContent = `${c.counts.records.toLocaleString()} source and evidence records · ${c.counts.vectors.toLocaleString()} search vectors. Chart numbers remain outside numerical execution.`;
    $("cost-footer").textContent =
      `${c.cost_model.unit === "milliseconds" ? "Measured initial cost model" : "Initial cost estimates"} · Source comparability unverified`;
    $("scope").textContent = `${Object.keys(c.papers).length} papers · RocksDB + FAISS`;
    $("scope").title = `${Object.values(c.papers)
      .map((p) => p.short_name)
      .join(" · ")}`;
    c.examples.forEach((e, i) => {
      const b = el("button", undefined, i < 3 ? "" : "example");
      if (i < 3) b.append(el("span", e.category));
      b.append(document.createTextNode(" " + e.question));
      b.type = "button";
      b.onclick = () => {
        $("question").value = e.question;
        $("question").focus();
      };
      if (i < 3) $("examples").append(b);
      const more = el("button", `${e.category} · ${e.question}`, "example");
      more.type = "button";
      more.onclick = b.onclick;
      $("all-examples").append(more);
    });
    $("query-details").append(details("Startup catalog work", c.startup));
  })
  .catch((e) => {
    $("status").textContent = e.message;
  });
