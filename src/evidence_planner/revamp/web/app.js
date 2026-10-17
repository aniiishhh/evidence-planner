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
  const a = el("a", s.paper);
  a.href = s.url;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  line.append(a);
  if (s.page) line.append(el("span", `Page ${s.page}`));
  if (s.caption) line.append(el("span", s.caption));
  return line;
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
  if (r.measurements.length) {
    if (data.query.kind === "numerical")
      target.append(
        el(
          "p",
          "Result within one indexed source column. Missing values and measurements with unresolved units are excluded.",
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
  for (const e of r.evidence.filter((e) => e.id)) {
    const item = el("article", undefined, "evidence");
    item.append(source(e.source), el("blockquote", e.text));
    item.append(
      el(
        "p",
        `${e.kind} · cosine ${e.score.toFixed(3)} (similarity, not confidence)`,
        "note",
      ),
    );
    target.append(item);
  }
  const sources = [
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
  target.append(el("p", data.qualification, "note"));
}
function showPlanner(data) {
  const target = $("planner");
  target.replaceChildren();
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
    [Math.round(data.timing.resolution_ms) + " ms", "Language resolution"],
    [Math.round(data.timing.embedding_ms) + " ms", "Query embedding"],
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
      "The lowest estimated cost among eligible paths wins. Costs are initial analytical work units, not predicted milliseconds. Unmeasured alternatives have no observed time.",
      "note",
    ),
  );
  const table = el("table"),
    h = el("tr");
  ["Access path", "Estimated cost", "Observed", "Eligibility"].forEach((s) =>
    h.append(el("th", s)),
  );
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
      "Natural language is resolved with validated templates or a bounded Qwen call. Database code validates the scope, estimates eligible routes and executes the selected route. Results here are original evidence and stored numbers.",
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
        ? "Reported source value"
        : "Retrieved evidence";
    $("route-shortcut").textContent = `${data.selected} · See planner`;
    $("route-shortcut").onclick = () => tab("tab-planner", true);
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
    $("scope").textContent = `${Object.values(c.papers)
      .map((p) => p.short_name)
      .join(" · ")}`;
    c.examples.forEach((e, i) => {
      const b = el("button", undefined, i < 3 ? "" : "example");
      if (i < 3) b.append(el("span", e.category));
      b.append(document.createTextNode(e.question));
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
