"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (cls) node.className = cls;
  return node;
};

const tabPairs = [
  ["tab-results", "results"],
  ["tab-planner", "planner"],
  ["tab-query", "query-details"],
];
let catalog = null;
let currentData = null;
let busy = false;
let traceHasPlayed = false;

function scrollBehavior() {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ? "auto" : "smooth";
}

function tab(id, focus = false) {
  for (const [buttonId, panelId] of tabPairs) {
    const active = buttonId === id;
    $(buttonId).setAttribute("aria-selected", String(active));
    $(buttonId).tabIndex = active ? 0 : -1;
    $(panelId).hidden = !active;
  }
  if (focus) $(id).focus();
  if (id === "tab-planner" && !traceHasPlayed) replayTrace();
}

tabPairs.forEach(([buttonId], index) => {
  $(buttonId).addEventListener("click", () => tab(buttonId));
  $(buttonId).addEventListener("keydown", (event) => {
    let next;
    if (event.key === "ArrowRight") next = (index + 1) % tabPairs.length;
    if (event.key === "ArrowLeft") next = (index + tabPairs.length - 1) % tabPairs.length;
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = tabPairs.length - 1;
    if (next !== undefined) {
      event.preventDefault();
      tab(tabPairs[next][0], true);
    }
  });
});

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
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("The server returned an unreadable response.");
  }
  if (!response.ok) throw new Error(data.error || "Request failed");
  return data;
}

function formatMs(value, digits = 2) {
  return hasNumber(value) ? `${Number(value).toFixed(digits)} ms` : "Not measured";
}

function hasNumber(value) {
  return value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value));
}

function pretty(value) {
  if (value === null || value === undefined || value === "") return "—";
  if (Array.isArray(value)) return value.length ? value.map(pretty).join(", ") : "—";
  if (typeof value === "object") {
    if (value.metric) return `${value.metric}${value.unit ? ` (${value.unit})` : ""}`;
    if (value.name) return value.name;
    return JSON.stringify(value);
  }
  return String(value).replaceAll("_", " ");
}

function details(title, value, { open = false, cls = "" } = {}) {
  const disclosure = el("details", undefined, cls);
  disclosure.open = open;
  const summary = el("summary", title);
  const content = el("pre", typeof value === "string" ? value : JSON.stringify(value, null, 2));
  disclosure.append(summary, content);
  return disclosure;
}

function table(headers, rows, { className = "", rowIds = [] } = {}) {
  const wrap = el("div", undefined, `table-wrap ${className}`.trim());
  const result = el("table");
  const head = el("thead");
  const headRow = el("tr");
  headers.forEach((label) => {
    const th = el("th", label);
    th.scope = "col";
    headRow.append(th);
  });
  head.append(headRow);
  const body = el("tbody");
  rows.forEach((cells, index) => {
    const row = el("tr");
    if (rowIds[index]) row.id = `evidence-${rowIds[index]}`;
    cells.forEach((cell) => {
      const td = el("td");
      if (cell instanceof Node) td.append(cell);
      else td.textContent = cell === null || cell === undefined ? "—" : String(cell);
      row.append(td);
    });
    body.append(row);
  });
  result.append(head, body);
  wrap.append(result);
  return wrap;
}

function sourceLink(source) {
  if (!source) return el("span", "Source unavailable");
  const label = [source.paper || "Source", source.page ? `page ${source.page}` : ""]
    .filter(Boolean)
    .join(" · ");
  const link = el(source.url ? "a" : "span", label);
  if (source.url) {
    link.href = source.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  }
  return link;
}

function sourceMeta(source) {
  const line = el("div", undefined, "source-meta");
  line.append(sourceLink(source));
  if (source?.synthetic) line.append(el("span", "Fictional data", "source-tag"));
  if (source?.caption) line.title = source.caption;
  return line;
}

function sourceCrop(source) {
  if (!source?.crop_url) return null;
  const disclosure = el("details", undefined, "source-crop-details");
  disclosure.append(el("summary", "View source page crop"));
  const image = el("img", undefined, "source-crop");
  image.src = source.crop_url;
  image.alt = source.caption || `Source crop from ${source.paper || "the paper"}${source.page ? `, page ${source.page}` : ""}`;
  image.loading = "lazy";
  disclosure.append(image);
  if (source.caption) disclosure.append(el("p", source.caption, "note"));
  return disclosure;
}

function exampleCategory(question) {
  const category = (question.category || "other").toLowerCase();
  return ({ numerical: "Numerical", chart: "Chart", semantic: "Semantic" })[category] || category.replaceAll("_", " ");
}

function evidenceMode(question) {
  const mode = (question.evidence_mode || "").toLowerCase();
  if (!mode || mode === "none") return "";
  if (mode.includes("image") || mode.includes("pixel")) return "Metadata + image";
  if (mode.includes("metadata")) return "Stored metadata";
  return mode.replaceAll("_", " ");
}

function useExample(question) {
  $("question").value = question.question;
  $("question").focus();
  $("more-examples").open = false;
  $("query-form").scrollIntoView({ block: "center", behavior: scrollBehavior() });
}

function renderExampleButton(question, featured = false) {
  const button = el("button", undefined, featured ? "featured-example" : "question-option");
  button.type = "button";
  button.addEventListener("click", () => useExample(question));
  const meta = el("span", undefined, "example-meta");
  meta.append(el("span", exampleCategory(question), "category-label"));
  if (question.subcategory) meta.append(el("span", question.subcategory.replaceAll("_", " "), "subcategory-label"));
  const mode = evidenceMode(question);
  if (mode) meta.append(el("span", mode, "mode-label"));
  button.append(meta, el("span", question.question, "example-question"));
  return button;
}

function renderExampleBrowser(questions) {
  const featuredIds = new Set(catalog.workload?.featured_ids || []);
  const featured = featuredIds.size
    ? featuredIds.size >= 3
      ? questions.filter((item) => featuredIds.has(item.id)).slice(0, 3)
      : [...questions.filter((item) => featuredIds.has(item.id)), ...questions.filter((item) => !featuredIds.has(item.id))].slice(0, 3)
    : questions.slice(0, 3);
  featured.forEach((question) => $("examples").append(renderExampleButton(question, true)));

  const count = catalog.workload?.count || questions.length;
  $("example-count").textContent = `${count} curated prompts`;
  $("more-title").textContent = `Browse all ${count} questions`;

  const categories = [...new Set(questions.map((question) => question.category || "other"))].sort();
  categories.forEach((category) => {
    const option = el("option", exampleCategory({ category }));
    option.value = category;
    $("category-filter").append(option);
  });

  const update = () => {
    const search = $("example-search").value.trim().toLowerCase();
    const category = $("category-filter").value;
    const visible = questions.filter((question) => {
      const matchesCategory = category === "all" || question.category === category;
      const haystack = [question.question, question.category, question.subcategory, question.evidence_mode].join(" ").toLowerCase();
      return matchesCategory && (!search || haystack.includes(search));
    });
    $("all-examples").replaceChildren(...visible.map((question) => renderExampleButton(question)));
    $("browse-count").textContent = `${visible.length} of ${questions.length} questions`;
  };
  $("example-search").addEventListener("input", update);
  $("category-filter").addEventListener("change", update);
  update();
}

function answerTarget(citation, data) {
  const source = data.answer?.sources?.[citation];
  const ids = source?.record_ids || (source?.record_id ? [source.record_id] : []);
  for (const id of ids) {
    if (data.result?.evidence?.some((item) => item.id === id || item.source_record_id === id)) return `evidence-${id}`;
    if (data.result?.measurements?.some((item) => item.id === id)) return `evidence-${id}`;
  }
  return "results";
}

function showAnswer(data) {
  const area = $("answer-copy");
  area.replaceChildren();
  const answer = data.answer;
  if (!answer) {
    area.append(el("p", "The database returned source results without a written answer. Inspect the evidence below.", "note"));
    return;
  }
  if (!["grounded_candidate", "executed_facts"].includes(answer.status)) {
    area.append(el("p", "A grounded answer could not be written for this result. The retrieved evidence is available below.", "note"));
  } else {
    (answer.sentences || []).forEach((sentence) => {
      const paragraph = el("p", sentence.text, "answer-sentence");
      (sentence.citations || []).forEach((citation) => {
        const link = el("a", `[${citation}]`, "citation-link");
        const target = answerTarget(citation, data);
        link.href = `#${target}`;
        link.title = answer.sources?.[citation]?.source
          ? `${answer.sources[citation].source.paper}, page ${answer.sources[citation].source.page || "unknown"}`
          : "View supporting evidence";
        link.addEventListener("click", (event) => {
          event.preventDefault();
          tab("tab-results");
          requestAnimationFrame(() => {
            const node = document.getElementById(target);
            if (node) {
              for (let parent = node.parentElement; parent; parent = parent.parentElement) {
                if (parent.tagName === "DETAILS") parent.open = true;
              }
              node.scrollIntoView({ block: "center", behavior: scrollBehavior() });
            }
            else $("results").focus();
          });
        });
        paragraph.append(document.createTextNode(" "), link);
      });
      area.append(paragraph);
    });
  }
  const qualification = $("answer-qualification");
  qualification.replaceChildren();
  if (answer.limitations?.length) qualification.append(el("p", answer.limitations.join(" "), "note"));
  if (data.resolution?.source_list_coverage?.some((item) => item.unmatched_keys?.length)) {
    const unmatched = data.resolution.source_list_coverage.flatMap((item) => item.unmatched_keys || []);
    qualification.append(el("p", `No exact result-table match for source names: ${[...new Set(unmatched)].join(", ")}.`, "note"));
  }
}

function showResults(data) {
  const target = $("results");
  target.replaceChildren();
  const result = data.result || {};
  const groups = result.analytical?.groups || [];
  const comparisonGroups = groups.filter((group) => group.comparison_rows);

  if (groups.length && !comparisonGroups.length) {
    target.append(el("h3", "Computed from stored source values"));
    target.append(table(
      ["Group", "Result", "Unit", "Contributing values"],
      groups.map((group) => [
        group.keys?.length ? group.keys.map((key) => key ?? "Unknown").join(" · ") : group.column || "Selected source column",
        group.distinct_values?.length ? `${group.distinct_values.join(", ")} (${group.value} distinct)` : group.value ?? "Undefined",
        group.unit || "—",
        String(group.contributing_count ?? "—"),
      ]),
    ));
    target.append(el("p", "This is a descriptive calculation over the selected stored source column. Missing values are not treated as zero.", "note"));
  }

  comparisonGroups.forEach((group) => {
    target.append(el("h3", "Matching source rows"));
    target.append(el("p", `${group.value} matches · ${group.contributing_count} comparable rows · ${group.unknown_count} unknown`, "note"));
    if (group.comparison_rows?.length) {
      const first = group.comparison_rows[0];
      target.append(table(
        ["Row", first.left_column, "Comparison", first.right_column],
        group.comparison_rows.map((row) => [row.row, row.left, row.symbol, row.right]),
      ));
    }
    if (group.source) target.append(sourceMeta(group.source));
  });

  const measurements = result.measurements || [];
  if (measurements.length) {
    target.append(el("h3", comparisonGroups.length ? "Linked measurements" : "Reported source values"));
    const displayed = measurements.slice(0, 10);
    target.append(table(
      ["Reported row", "Metric", "Value", "Unit", "Source"],
      displayed.map((item) => [item.row || "—", item.column ? `${item.column}${item.section ? ` · ${item.section}` : ""}` : "—", item.raw_token || item.value, item.unit || "—", sourceLink(item.source)]),
      { rowIds: displayed.map((item) => item.id) },
    ));
    if (measurements.length > displayed.length) {
      const disclosure = el("details", undefined, "more-results");
      disclosure.append(el("summary", `Show all ${measurements.length} linked measurements`));
      disclosure.append(table(
        ["Reported row", "Metric", "Value", "Unit", "Source"],
        measurements.slice(displayed.length).map((item) => [item.row || "—", item.column ? `${item.column}${item.section ? ` · ${item.section}` : ""}` : "—", item.raw_token || item.value, item.unit || "—", sourceLink(item.source)]),
        { rowIds: measurements.slice(displayed.length).map((item) => item.id) },
      ));
      target.append(disclosure);
    }
  }

  const chartFacts = (result.evidence || []).filter((item) => item.chart_relation);
  if (chartFacts.length) {
    target.append(el("h3", "Reported chart relationships"));
    target.append(table(
      ["Panel", "Category", "Series", "Relationship", "Compared with"],
      chartFacts.map(({ chart_relation: relation }) => [
        relation.panel?.text || "—", relation.category?.text || "—", relation.left_series?.text || "—",
        ({ higher: "Higher", lower: "Lower", indistinguishable: "Too close to distinguish" })[relation.relation] || relation.relation,
        relation.right_series?.text || "—",
      ]),
    ));
    const figureSources = new Map();
    chartFacts.forEach((item) => {
      const source = item.source;
      if (source?.crop_url && !figureSources.has(source.region_id || source.crop_url)) figureSources.set(source.region_id || source.crop_url, source);
    });
    figureSources.forEach((source) => {
      const disclosure = el("details", undefined, "figure-source");
      disclosure.append(el("summary", `Source figure · ${source.paper || "paper"}${source.page ? ` · page ${source.page}` : ""}`));
      disclosure.append(sourceMeta(source));
      const crop = sourceCrop(source);
      if (crop) {
        crop.open = true;
        disclosure.append(crop);
      }
      target.append(disclosure);
    });
  }

  const chartInfo = data.resolution?.chart_reading;
  if (chartInfo?.status && chartInfo.status !== "not_required") {
    const message = ({
      metadata_only: "This answer used stored chart metadata. The original image was not needed for the requested relationship.",
      ok: "Original figure imagery was inspected for this answer.",
      unavailable: "Original image inspection was unavailable; stored source evidence remains below.",
    })[chartInfo.status] || `Chart evidence mode: ${chartInfo.status.replaceAll("_", " ")}.`;
    target.append(el("p", message, "note chart-mode-note"));
  }

  const evidence = (result.evidence || []).filter((item) => item.text && !item.chart_relation);
  if (evidence.length) {
    target.append(el("h3", measurements.length || groups.length ? "Supporting source evidence" : "Source evidence"));
    const citedKeys = new Set((data.answer?.sentences || []).flatMap((sentence) => sentence.citations || []));
    const citedRecords = new Set([...citedKeys].flatMap((key) => {
      const source = data.answer?.sources?.[key];
      return source?.record_ids || (source?.record_id ? [source.record_id] : []);
    }));
    const extra = el("details", undefined, "more-results");
    extra.append(el("summary", "Additional retrieved context"));
    evidence.forEach((item) => {
      const article = el("article", undefined, "evidence-item");
      if (item.id) article.id = `evidence-${item.id}`;
      article.append(sourceMeta(item.source));
      article.append(el("p", item.text, "evidence-text"));
      const crop = sourceCrop(item.source);
      if (crop) article.append(crop);
      const metadata = {};
      for (const key of ["kind", "score", "qualification", "source_record_id", "char_span"]) {
        if (item[key] !== undefined) metadata[key] = item[key];
      }
      if (Object.keys(metadata).length) article.append(details("Source record details", metadata));
      if (!citedRecords.size || citedRecords.has(item.id) || citedRecords.has(item.source_record_id)) target.append(article);
      else extra.append(article);
    });
    if (extra.childElementCount > 1) target.append(extra);
  }

  const coverage = result.evidence?.filter((item) => item.chart_coverage) || [];
  if (coverage.length) target.append(details("Chart coverage and limits", coverage.map((item) => item.text).filter(Boolean).join("\n\n")));
  if (!measurements.length && !groups.length && !evidence.length && !chartFacts.length) {
    target.append(el("p", "No source rows or passages were returned for this question.", "note"));
  }
  if (data.query?.kind === "hybrid") {
    target.append(el("p", "Measurements are linked through references to the retrieved sources. This is a bounded evidence set, not a complete ranking across the collection.", "note"));
  }
  if (data.qualification) target.append(details("Evidence qualification", data.qualification));
}

function costDescription(data) {
  return data.cost_model?.unit === "milliseconds"
    ? { unit: "ms", title: "Estimated database time", note: "The selected route minimizes the active model’s estimated database time. This estimate excludes query interpretation, answer writing, and network latency." }
    : { unit: "work units", title: "Estimated database work", note: "The selected route minimizes analytical work units. These are relative cost estimates, not milliseconds." };
}

function routeIsReference(plan) {
  return plan.role === "reference" || ["N_SCAN", "P05_SCAN", "P06_SCAN"].includes(plan.id);
}

function renderCandidateFigure(plans, comparison, data, selectedId) {
  const { unit } = costDescription(data);
  const measured = new Map((comparison?.measurements || []).map((item) => [item.plan, item]));
  const eligible = plans.filter((plan) => plan.eligible && hasNumber(plan.estimated_cost_units));
  const estimateMax = Math.max(1, ...eligible.map((plan) => Number(plan.estimated_cost_units)));
  const measuredMax = Math.max(1, ...[...measured.values()].map((item) => Number(item.observed_ms) || 0));
  const figure = el("figure", undefined, "estimate-figure");
  figure.append(el("figcaption", comparison ? "Estimates and measured execution times" : "Estimated cost of eligible routes"));
  eligible.forEach((plan) => {
    const row = el("div", undefined, `estimate-row${plan.id === selectedId ? " is-selected" : ""}`);
    const route = el("div", undefined, "estimate-route");
    route.append(el("strong", plan.id), el("span", plan.label));
    if (plan.id === selectedId) route.append(el("span", "Cost-selected", "selected-tag"));
    row.append(route);
    const lanes = el("div", undefined, "estimate-lanes");
    const predicted = el("div", undefined, "bar-lane");
    const predictedValue = Number(plan.estimated_cost_units);
    const estimateFill = el("span", undefined, "bar-fill estimate-fill");
    estimateFill.style.width = `${Math.max(1, Math.min(100, predictedValue / estimateMax * 100))}%`;
    const estimateTrack = el("span", undefined, "bar-track");
    estimateTrack.append(estimateFill);
    predicted.append(el("span", `${costDescription(data).title} · ${predictedValue.toFixed(2)} ${unit}`, "bar-label"), estimateTrack);
    lanes.append(predicted);
    const measurement = measured.get(plan.id);
    if (comparison) {
      const actual = el("div", undefined, "bar-lane");
      if (measurement?.status === "ok" && hasNumber(measurement.observed_ms)) {
        const actualFill = el("span", undefined, "bar-fill observed-fill");
        actualFill.style.width = `${Math.max(1, Math.min(100, Number(measurement.observed_ms) / measuredMax * 100))}%`;
        const actualTrack = el("span", undefined, "bar-track");
        actualTrack.append(actualFill);
        actual.append(el("span", `Measured · ${formatMs(measurement.observed_ms)}`, "bar-label"), actualTrack);
      } else {
        actual.append(el("span", measurement?.error || "Not measured in this pass", "bar-label"));
      }
      lanes.append(actual);
    }
    row.append(lanes);
    figure.append(row);
  });
  if (!eligible.length) figure.append(el("p", "No eligible route estimates were returned for this operation.", "note"));
  return figure;
}

function comparisonSummary(comparison) {
  const box = el("section", undefined, "comparison-summary");
  box.append(el("h4", "Measured comparison"));
  if (comparison.equivalent_outputs) {
    box.append(el("p", `All measured routes returned equivalent outputs. Lowest observed in this pass: ${comparison.fastest} at ${formatMs(comparison.fastest_ms)}.`, "comparison-result"));
    if (comparison.within_20_percent !== null && comparison.within_20_percent !== undefined) {
      box.append(el("p", comparison.within_20_percent
        ? "The cost-selected route was within 20% of the lowest observed time in this pass."
        : "The cost-selected route was more than 20% above the lowest observed time in this pass.", "note"));
    }
  } else {
    box.append(el("p", "This pass did not confirm equivalent outputs for every measured route. Treat these times as separate results, not a same-output speed comparison.", "comparison-result"));
  }
  const order = comparison.measurement_order?.length ? comparison.measurement_order.join(" → ") : "Unavailable";
  box.append(el("p", `Measurement order: ${order}`, "note"));
  box.append(el("p", comparison.method || "One diagnostic pass; timings depend on resident indexes, execution order, and cache state.", "note"));
  return box;
}

function showPlanner(data) {
  const target = $("planner");
  target.replaceChildren();
  const steps = data.steps?.length ? data.steps : [{ step: 1, label: "Query operation", selected: data.selected, plans: data.plans || [], observed_ms: data.result?.observed_ms }];
  const comparisons = new Map((data.comparisons || []).map((item) => [item.step, item]));
  const traceHeader = el("div", undefined, "trace-heading");
  traceHeader.append(el("div", undefined, "trace-heading-copy"));
  traceHeader.querySelector("div").append(el("h3", "Execution path"), el("p", "Completed execution · trace replayed after the result", "note"));
  const replay = el("button", "Replay trace", "text-button");
  replay.type = "button";
  replay.addEventListener("click", replayTrace);
  traceHeader.append(replay);
  target.append(traceHeader);

  const flow = data.execution_flow || [];
  if (flow.length) {
    const list = el("ol", undefined, "trace-list");
    list.id = "execution-trace";
    flow.forEach((stage, index) => {
      const item = el("li", undefined, "trace-item");
      item.style.setProperty("--trace-index", index);
      const copy = el("div", undefined, "trace-copy");
      copy.append(el("strong", stage.label || stage.id), el("span", hasNumber(stage.elapsed_ms) ? formatMs(stage.elapsed_ms) : "Time not reported"));
      item.append(el("span", "✓", "trace-check"), copy);
      list.append(item);
    });
    target.append(list);
  } else {
    target.append(el("p", "The backend did not return a staged trace for this request.", "note"));
  }

  const description = costDescription(data);
  target.append(el("h3", "Candidate routes"), el("p", description.note, "note"));
  steps.forEach((step, index) => {
    const comparison = comparisons.get(step.step || index + 1);
    const plans = step.plans || [];
    const primary = plans.filter((plan) => !routeIsReference(plan) || plan.id === step.selected);
    const references = plans.filter((plan) => routeIsReference(plan) && plan.id !== step.selected);
    const section = el("section", undefined, "operation-plan");
    const title = step.compiled?.operation || step.label || `Operation ${index + 1}`;
    section.append(el("h4", `Operation ${index + 1} · ${String(title).toUpperCase()}`));
    const selected = plans.find((plan) => plan.id === step.selected);
    const selectedBand = el("div", undefined, "selected-band");
    selectedBand.append(el("span", "Cost-selected route", "selected-label"));
    selectedBand.append(el("strong", step.selected || "Route not reported"));
    if (selected?.label) selectedBand.append(el("span", selected.label, "selected-description"));
    if (hasNumber(step.observed_ms)) selectedBand.append(el("span", `Selected execution · ${formatMs(step.observed_ms)}`, "selected-observed"));
    section.append(selectedBand);
    section.append(renderCandidateFigure(primary, comparison, data, step.selected));

    const measurements = new Map((comparison?.measurements || []).map((item) => [item.plan, item]));
    section.append(table(
      ["Access path", description.title, comparison ? "Measured in pass" : "Comparison" , "Eligibility"],
      primary.map((plan) => {
        const measure = measurements.get(plan.id);
        const estimate = plan.eligible && hasNumber(plan.estimated_cost_units)
          ? `${Number(plan.estimated_cost_units).toFixed(2)} ${description.unit}` : "—";
        const observed = comparison
          ? measure?.status === "ok" ? formatMs(measure.observed_ms) : measure?.error || "Not measured"
          : "Not measured";
        return [routeCell(plan, step.selected),
          estimate, observed, plan.eligible ? "Eligible" : plan.reason || "Not eligible"];
      }),
    ));

    if (comparison) section.append(comparisonSummary(comparison));
    if (references.length) {
      const referenceDisclosure = el("details", undefined, "reference-routes");
      const measuredReferenceCount = references.filter((plan) => measurements.has(plan.id)).length;
      referenceDisclosure.append(el("summary", `Reference paths · ${measuredReferenceCount ? `${measuredReferenceCount} measured` : "not included"}`));
      referenceDisclosure.append(el("p", "Scan paths provide a reference baseline. They are excluded from the primary route comparison unless requested.", "note"));
      referenceDisclosure.append(table(
        ["Reference path", description.title, "Measured in pass", "Eligibility"],
        references.map((plan) => {
          const measure = measurements.get(plan.id);
          return [routeCell(plan, step.selected), plan.eligible && hasNumber(plan.estimated_cost_units) ? `${Number(plan.estimated_cost_units).toFixed(2)} ${description.unit}` : "—",
            measure?.status === "ok" ? formatMs(measure.observed_ms) : measure?.error || "Not included in this pass",
            plan.eligible ? "Eligible" : plan.reason || "Not eligible"];
        }),
      ));
      section.append(referenceDisclosure);
    }
    target.append(section);
  });

  target.append(details("Operator counters", {
    result: data.result?.work,
    vector_search: data.result?.vector_work,
  }));
  target.append(details("Route estimates and assumptions", data.plans || steps.map((step) => step.plans)));
}

function routeCell(plan, selected) {
  const cell = el("span", undefined, `route-cell${plan.id === selected ? " selected-route-cell" : ""}`);
  cell.append(el("strong", plan.id), el("span", plan.label || ""));
  if (plan.id === selected) cell.append(el("span", "Cost-selected", "selected-tag"));
  return cell;
}

function replayTrace() {
  const trace = $("execution-trace");
  if (!trace) return;
  trace.classList.remove("trace-replay");
  void trace.offsetWidth;
  trace.classList.add("trace-replay");
  traceHasPlayed = true;
}

function compiledFallback(data) {
  const scope = data.resolution?.compiled_scope || data.resolution?.scope?.executable_scope || data.resolution?.scope || {};
  const typed = data.query || {};
  const operations = typed.steps?.length ? typed.steps : [{ operation: typed.operation || typed.kind || "retrieve" }];
  return operations.map((operation, index) => ({
    step: index + 1,
    kind: typed.kind || scope.kind || "query",
    operation: operation.operation || typed.operation || "retrieve",
    scope: scope.paper_ids || scope.papers || [],
    inputs: operation.selections || operation.selection || [],
    filters: operation.conditions || operation.row_predicates || [],
    group_by: operation.group_by || [],
    limit: operation.limit,
    text: "Compiled operation details were not included in the response.",
  }));
}

function renderCompiledSummary(summary) {
  const block = el("article", undefined, "compiled-operation");
  const heading = `${summary.operation || "Query"}${summary.kind ? ` · ${summary.kind}` : ""}`;
  block.append(el("h4", `Step ${summary.step || 1} · ${heading}`));
  if (summary.text) block.append(el("p", summary.text, "compiled-description"));
  const fields = [
    ["Scope", summary.scope],
    ["Inputs", summary.inputs],
    ["Filters", summary.filters],
    ["Grouped by", summary.group_by],
  ].filter(([, value]) => Array.isArray(value) ? value.length : value !== undefined && value !== null && value !== "");
  if (summary.limit !== undefined && summary.limit !== null) fields.push(["Result limit", summary.limit]);
  if (summary.direction) fields.push(["Order", summary.direction]);
  if (summary.comparison) fields.push(["Comparison", summary.comparison]);
  if (summary.count_mode) fields.push(["Count mode", summary.count_mode]);
  if (summary.population) fields.push(["Population", summary.population]);
  const list = el("dl", undefined, "compiled-fields");
  fields.forEach(([label, value]) => list.append(el("dt", label), el("dd", pretty(value))));
  if (fields.length) block.append(list);
  return block;
}

function timingRows(timing = {}) {
  const labels = {
    resolution_ms: "Question resolution and compilation",
    embedding_ms: "Question embedding",
    planning_ms: "Route estimation and selection",
    operator_ms: "Selected database execution",
    materialization_ms: "Source record materialization",
    answer_context_ms: "Answer evidence preparation",
    chart_reading_ms: "Original image inspection",
    synthesis_ms: "Answer writing and checks",
    alternative_comparison_ms: "Additional route comparison work",
    total_ms: "End-to-end request",
  };
  return Object.entries(labels)
    .filter(([key]) => timing[key] !== undefined && timing[key] !== null)
    .map(([key, label]) => [label, formatMs(timing[key])]);
}

function showQuery(data) {
  const target = $("query-details");
  target.replaceChildren();
  const summary = data.compiled_summary?.length ? data.compiled_summary : compiledFallback(data);
  target.append(el("h3", "Compiled from the question"));
  target.append(el("p", "This is the typed operation the database executed, summarized from the compiler output.", "note"));
  summary.forEach((step) => target.append(renderCompiledSummary(step)));
  target.append(el("h3", "Timing breakdown"));
  const rows = timingRows(data.timing);
  if (rows.length) target.append(table(["Stage", "Time"], rows));
  else target.append(el("p", "Timing details were not returned.", "note"));
  target.append(details("Question interpretation and evidence scope", data.resolution));
  target.append(details("Typed request sent to the database", data.query));
  target.append(details("Generation, cost model, and startup", {
    generation_id: data.generation_id,
    cost_model: data.cost_model,
    startup: catalog?.startup,
  }));
}

function showOutput(data) {
  currentData = data;
  const kind = data.compiled_summary?.[0]?.kind || data.resolution?.compiled_scope?.kind || data.query?.kind || "evidence";
  $("answer-kind").textContent = kind === "numerical" ? "Computed or reported values" : kind === "hybrid" ? "Linked evidence and measurements" : "Retrieved evidence";
  $("headline").textContent = data.headline || "Query completed";
  const selected = data.selected ? `Cost-selected route · ${data.selected}` : "View execution plan";
  $("route-shortcut").textContent = `${selected} · Planner`;
  $("route-shortcut").onclick = () => tab("tab-planner", true);
  showAnswer(data);
  showResults(data);
  showPlanner(data);
  showQuery(data);
  tab("tab-results");
  traceHasPlayed = false;
  $("output").hidden = false;
  $("examples").hidden = true;
  $("more-examples").open = false;
  $("answer-title").focus({ preventScroll: true });
  $("output").scrollIntoView({ block: "start", behavior: scrollBehavior() });
}

async function run(question) {
  if (busy) return;
  busy = true;
  const measure = $("measure-alternatives").checked;
  const request = {
    question,
    synthesize: true,
    measure_alternatives: measure,
    include_reference_plans: measure && $("include-references").checked,
  };
  const button = $("submit");
  button.disabled = true;
  button.querySelector("span").textContent = "Running…";
  $("query-form").setAttribute("aria-busy", "true");
  $("status").textContent = "Running the query. The answer and execution trace will appear when it completes.";
  $("output").hidden = true;
  $("clarification").hidden = true;
  try {
    const data = await api("/api/run", request);
    if (data.status !== "ok") {
      const panel = $("clarification");
      panel.replaceChildren(el("h2", data.message || "The question needs clarification."));
      if (data.options?.length) {
        panel.append(el("p", "Choose one of the source fields below to continue.", "note"));
        const options = el("div", undefined, "clarification-options");
        data.options.forEach((option) => {
          const choice = el("button", option.label, "secondary-button");
          choice.type = "button";
          choice.addEventListener("click", () => runChoice(question, option.id));
          options.append(choice);
        });
        panel.append(options);
      }
      panel.hidden = false;
      $("status").textContent = "No database route was executed for this question.";
      panel.scrollIntoView({ block: "center", behavior: scrollBehavior() });
      return;
    }
    showOutput(data);
    $("status").textContent = "Query complete. The answer, evidence, and completed execution trace are ready.";
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    busy = false;
    button.disabled = false;
    button.querySelector("span").textContent = "Run query";
    $("query-form").removeAttribute("aria-busy");
  }
}

async function runChoice(question, choice) {
  if (busy) return;
  busy = true;
  const measure = $("measure-alternatives").checked;
  const request = {
    question,
    choice,
    synthesize: true,
    measure_alternatives: measure,
    include_reference_plans: measure && $("include-references").checked,
  };
  $("status").textContent = "Running the clarified query. Results will appear when execution completes.";
  $("clarification").hidden = true;
  $("submit").disabled = true;
  try {
    const data = await api("/api/run", request);
    if (data.status === "ok") {
      showOutput(data);
      $("status").textContent = "Query complete. The answer, evidence, and completed execution trace are ready.";
    } else {
      $("clarification").replaceChildren(el("h2", data.message || "The question still needs clarification."));
      $("clarification").hidden = false;
    }
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    busy = false;
    $("submit").disabled = false;
  }
}

$("query-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (question) run(question);
});

$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("query-form").requestSubmit();
  }
});

$("measure-alternatives").addEventListener("change", (event) => {
  $("reference-option").hidden = !event.target.checked;
  if (!event.target.checked) $("include-references").checked = false;
});

api("/api/catalog")
  .then((data) => {
    catalog = data;
    const paperCount = Object.keys(data.papers || {}).length;
    const questionCount = data.workload?.count || data.examples?.length || 0;
    $("scope").textContent = `${paperCount} papers · ${questionCount} questions`;
    $("scope").title = Object.values(data.papers || {}).map((paper) => paper.short_name).join(" · ");
    $("cost-footer").textContent = data.cost_model?.unit === "milliseconds"
      ? "Database cost estimated from measured work"
      : "Database cost shown in analytical work units";
    const questions = Array.isArray(data.examples) ? data.examples : [];
    if (questions.length) renderExampleBrowser(questions);
    else {
      $("examples-heading").textContent = "No question examples are available";
      $("example-count").textContent = "";
      $("more-examples").hidden = true;
    }
    const countSummary = data.workload?.category_counts;
    if (countSummary) {
      const categoryText = Object.entries(countSummary).map(([name, count]) => `${count} ${name}`).join(" · ");
      $("example-count").title = `${categoryText}${data.workload.status ? ` · ${data.workload.status}` : ""}`;
    }
  })
  .catch((error) => {
    $("status").textContent = `Question examples could not be loaded: ${error.message}`;
    $("scope").textContent = "Collection unavailable";
  });
