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
let busy = false;
let traceHasPlayed = false;
let setEvidenceFilter = null;
let storyObserver = null;
let storyScrollCleanup = null;
const activeAnimations = new WeakMap();

function scrollBehavior() {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ? "auto" : "smooth";
}

function reducedMotion() {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches === true;
}

function animateIn(node, keyframes, { duration = 190, delay = 0 } = {}) {
  activeAnimations.get(node)?.cancel();
  activeAnimations.delete(node);
  if (reducedMotion() || typeof node.animate !== "function") return;
  const animation = node.animate(keyframes, { duration, delay, easing: "cubic-bezier(0.2, 0.65, 0.3, 1)" });
  activeAnimations.set(node, animation);
  animation.addEventListener("finish", () => {
    if (activeAnimations.get(node) === animation) activeAnimations.delete(node);
  }, { once: true });
  animation.addEventListener("cancel", () => {
    if (activeAnimations.get(node) === animation) activeAnimations.delete(node);
  }, { once: true });
}

function tab(id, focus = false) {
  for (const [buttonId, panelId] of tabPairs) {
    const active = buttonId === id;
    $(buttonId).setAttribute("aria-selected", String(active));
    $(buttonId).tabIndex = active ? 0 : -1;
    $(panelId).hidden = !active;
    if (active && !$("output").hidden) {
      animateIn($(panelId), [
        { opacity: 0.35, transform: "translateY(4px)" },
        { opacity: 1, transform: "translateY(0)" },
      ]);
    }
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
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", "Scrollable data table");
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

function sourceCropUrl(source) {
  if (!source?.crop_url) return null;
  try {
    const url = new URL(source.crop_url, window.location.href);
    if (url.origin !== window.location.origin || url.pathname !== "/api/crop") return null;
    if (url.searchParams.get("dataset") !== "revamp" || !url.searchParams.get("id")) return null;
    return `${url.pathname}${url.search}`;
  } catch {
    return null;
  }
}

function sourceCrop(source, kindLabel = "Source page crop") {
  const cropUrl = sourceCropUrl(source);
  if (!cropUrl) return null;
  const media = el("figure", undefined, "evidence-media");
  media.append(el("span", kindLabel, "evidence-kind"));
  const image = el("img", undefined, "evidence-media-image");
  image.src = cropUrl;
  image.alt = source.caption || `Source crop from ${source.paper || "the paper"}${source.page ? `, page ${source.page}` : ""}`;
  image.loading = "lazy";
  image.decoding = "async";
  const unavailable = el("p", "Source crop unavailable.", "evidence-caption");
  unavailable.hidden = true;
  image.addEventListener("error", () => {
    image.hidden = true;
    unavailable.hidden = false;
  }, { once: true });

  const caption = el("figcaption", undefined, "evidence-caption");
  caption.append(el("span", source.caption || `${source.paper || "Source"}${source.page ? ` · page ${source.page}` : ""}`));
  const link = el("a", "Open full crop", "evidence-source-link");
  link.href = cropUrl;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  caption.append(link);
  media.append(image, caption, unavailable);
  return media;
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

function answerOutcome(data) {
  const answer = data.answer;
  if (!answer) return { title: "Source results", message: "Database execution finished. Inspect the source results below.", tone: "neutral" };
  if (answer.status === "partial_evidence") return {
    title: "Partial answer", message: "A partial answer is available. Review the limitations and supporting evidence.", tone: "partial",
  };
  if (["grounded_candidate", "executed_facts"].includes(answer.status)) return {
    title: "Answer", message: "Answer ready. Source evidence and the execution trace are available below.", tone: "ready",
  };
  return { title: "No supported answer", message: "Database execution finished, but the answer did not pass its support checks. Inspect the retrieved evidence.", tone: "blocked" };
}

function startQueryClock(message) {
  const started = performance.now();
  $("status").textContent = message;
  return setInterval(() => {
    const seconds = Math.floor((performance.now() - started) / 1000);
    $("status").textContent = `${message} ${seconds}s elapsed. The execution trace appears after completion.`;
  }, 1000);
}

function showAnswer(data) {
  const area = $("answer-copy");
  area.replaceChildren();
  const qualification = $("answer-qualification");
  qualification.replaceChildren();
  const answer = data.answer;
  if (!answer) {
    area.append(el("p", "The database returned source results without a written answer. Inspect the evidence below.", "note"));
    return;
  }
  if (!["grounded_candidate", "executed_facts", "partial_evidence"].includes(answer.status)) {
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
          if (setEvidenceFilter) setEvidenceFilter("all", { announce: false });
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
  if (answer.status === "partial_evidence") {
    qualification.append(el("p", "This answer is incomplete. Supported statements are retained; unresolved parts are listed below.", "note"));
  }
  if (answer.limitations?.length) qualification.append(el("p", answer.limitations.join(" "), "note"));
  if (answer.provider_replayed) qualification.append(el("p",
    "Answer wording was reused from the request cache. This response time does not measure fresh answer generation.", "note"));
  const coverage = answer.measurement_coverage;
  if (coverage?.omitted_measurements > 0) qualification.append(el("p",
    `The explanation used ${coverage.included_measurements} of ${coverage.retrieved_measurements} retrieved measurements. This is a selected sample, not a complete table calculation.`, "note"));
  if (data.resolution?.source_list_coverage?.some((item) => item.unmatched_keys?.length)) {
    const unmatched = data.resolution.source_list_coverage.flatMap((item) => item.unmatched_keys || []);
    qualification.append(el("p", `No exact result-table match for source names: ${[...new Set(unmatched)].join(", ")}.`, "note"));
  }
}

function citedRecordIds(data) {
  const ids = new Set();
  const citedKeys = new Set((data.answer?.sentences || []).flatMap((sentence) => sentence.citations || []));
  citedKeys.forEach((key) => {
    const source = data.answer?.sources?.[key];
    const records = source?.record_ids || (source?.record_id ? [source.record_id] : []);
    records.forEach((id) => ids.add(id));
  });
  return ids;
}

function evidenceCategory(item) {
  const kind = String(item?.kind || "").toLowerCase();
  if (kind === "chart_context") return "text";
  if (item?.chart_relation || item?.chart_coverage || /chart|figure|visual_observation|source_image/.test(kind)) return "charts";
  if (/table|measurement/.test(kind)) return "tables";
  return "text";
}

function itemIsCited(item, ids) {
  return Boolean(item?.id && ids.has(item.id) || item?.source_record_id && ids.has(item.source_record_id));
}

function renderEvidenceArticle(item, category, chartStatus, citedIds, seenCrops = new Set()) {
  const article = el("article", undefined, "evidence-item");
  if (item.id) article.id = `evidence-${item.id}`;
  article.append(el("span", `${itemIsCited(item, citedIds) ? "Cited · " : ""}${evidenceLabelBase(item, category, chartStatus)}`, "evidence-kind"));
  article.append(sourceMeta(item.source));
  if (item.kind === "source_image" && item.text) {
    article.append(details("Image labels and provenance", item.text));
  } else if (item.text) {
    const text = String(item.text);
    const body = el("div", undefined, "evidence-text-body");
    if (text.length > 700) {
      const boundary = text.lastIndexOf(" ", 620);
      const excerpt = `${text.slice(0, boundary > 350 ? boundary : 620).trimEnd()}…`;
      const preview = el("p", excerpt, "evidence-text");
      const full = el("p", text, "evidence-text");
      full.hidden = true;
      const toggle = el("button", "Read full text", "evidence-text-toggle");
      toggle.type = "button";
      toggle.setAttribute("aria-expanded", "false");
      toggle.addEventListener("click", () => {
        const expanded = toggle.getAttribute("aria-expanded") !== "true";
        preview.hidden = expanded;
        full.hidden = !expanded;
        toggle.setAttribute("aria-expanded", String(expanded));
        toggle.textContent = expanded ? "Show shorter text" : "Read full text";
      });
      body.append(preview, full, toggle);
    } else {
      body.append(el("p", text, "evidence-text"));
    }
    article.append(body);
  }
  const cropLabel = category === "charts" ? "Figure source preview" : category === "tables" ? "Table source preview" : "Source page preview";
  const cropUrl = sourceCropUrl(item.source);
  if (cropUrl && !seenCrops.has(cropUrl)) {
    const crop = sourceCrop(item.source, cropLabel);
    if (crop) {
      article.append(crop);
      seenCrops.add(cropUrl);
    }
  }
  const metadata = {};
  for (const key of ["kind", "score", "qualification", "source_record_id", "char_span"]) {
    if (item[key] !== undefined) metadata[key] = item[key];
  }
  if (Object.keys(metadata).length) article.append(details("Source record details", metadata));
  return article;
}

function evidenceLabelBase(item, category, chartStatus) {
  const kind = String(item?.kind || "").toLowerCase();
  if (category === "charts") {
    if (["visual_observation", "source_image"].includes(kind)) {
      return chartStatus === "ok" ? "Image evidence" : "Source image";
    }
    if (kind === "chart_context" || kind === "figure") return "Retrieved figure text";
    return "Stored chart metadata";
  }
  if (category === "tables") return kind.includes("table") ? "Table row text" : "Reported table value";
  return kind === "passage" || kind === "passage_context" ? "Retrieved passage" : "Retrieved text";
}

function uniqueSourceCrops(items, label, seen = new Set()) {
  const nodes = [];
  items.forEach((item) => {
    const source = item?.source;
    const url = sourceCropUrl(source);
    if (!url || seen.has(url)) return;
    seen.add(url);
    const block = el("div", undefined, "evidence-source-block");
    block.append(sourceMeta(source));
    const crop = sourceCrop(source, label);
    if (crop) block.append(crop);
    nodes.push(block);
  });
  return nodes;
}

function evidenceOverview(specs) {
  const available = specs.filter((spec) => spec.count > 0 && spec.node);
  const total = available.reduce((sum, spec) => sum + spec.count, 0);
  if (!total) return null;
  const overview = el("section", undefined, "evidence-overview");
  overview.setAttribute("aria-label", "Retrieved evidence");
  const toolbar = el("div", undefined, "evidence-toolbar");
  const filters = el("div", undefined, "evidence-filters");
  filters.setAttribute("role", "group");
  filters.setAttribute("aria-label", "Filter retrieved evidence");
  const count = el("p", `${total} retrieved items`, "evidence-count");
  count.setAttribute("aria-live", "polite");
  toolbar.append(filters, count);
  overview.append(toolbar);

  const filterSpecs = [{ kind: "all", label: "All", count: total }, ...available.map((spec) => ({
    kind: spec.kind,
    label: spec.label,
    count: spec.count,
  }))];
  const buttons = new Map();
  filterSpecs.forEach((spec) => {
    const button = el("button", `${spec.label} (${spec.count})`, "evidence-filter");
    button.type = "button";
    button.setAttribute("aria-pressed", String(spec.kind === "all"));
    button.dataset.filter = spec.kind;
    button.addEventListener("click", () => applyEvidenceFilter(spec.kind));
    buttons.set(spec.kind, button);
    filters.append(button);
  });
  function applyEvidenceFilter(kind, { announce = true } = {}) {
    const selected = filterSpecs.some((spec) => spec.kind === kind) ? kind : "all";
    buttons.forEach((button, key) => button.setAttribute("aria-pressed", String(key === selected)));
    available.forEach((spec) => {
      const visible = selected === "all" || spec.kind === selected;
      spec.node.hidden = !visible;
      if (spec.extraDisclosure) {
        if (selected === spec.kind) spec.extraDisclosure.open = true;
        else if (selected === "all") spec.extraDisclosure.open = false;
      }
    });
    const selectedSpec = available.find((spec) => spec.kind === selected);
    count.textContent = selected === "all"
      ? `${total} retrieved items`
      : `${selectedSpec?.count || 0} items`;
    if (announce && !reducedMotion()) animateIn(count, [{ opacity: 0.55 }, { opacity: 1 }], { duration: 160 });
  }
  setEvidenceFilter = (kind, options) => applyEvidenceFilter(kind, options);
  return overview;
}

function showResults(data) {
  const target = $("results");
  target.replaceChildren();
  setEvidenceFilter = null;
  const result = data.result || {};
  const groups = result.analytical?.groups || [];
  const comparisonGroups = groups.filter((group) => group.comparison_rows);
  const measurements = result.measurements || [];
  const chartInfo = data.resolution?.chart_reading;
  const citedIds = citedRecordIds(data);
  const evidence = (result.evidence || []).filter((item) => item && item.kind !== "join_provenance");
  const tableEvidence = evidence.filter((item) => evidenceCategory(item) === "tables" && item.text);
  const chartEvidence = evidence.filter((item) => evidenceCategory(item) === "charts");
  const chartFacts = chartEvidence.filter((item) => item.chart_relation);
  const chartCoverage = chartEvidence.filter((item) => item.chart_coverage);
  const chartContext = chartEvidence.filter((item) => !item.chart_relation && !item.chart_coverage);
  const textEvidence = evidence.filter((item) => evidenceCategory(item) === "text" && item.text);
  const specs = [];

  if (measurements.length || groups.length || tableEvidence.length) {
    const tableGroup = el("section", undefined, "evidence-group");
    tableGroup.dataset.evidenceKind = "tables";
    const citedMeasurements = measurements.filter((item) => itemIsCited(item, citedIds));
    const citedTableEvidence = tableEvidence.filter((item) => itemIsCited(item, citedIds));
    const tableHasCitations = citedMeasurements.length > 0 || citedTableEvidence.length > 0;
    const additional = [];
    let itemCount = measurements.length + tableEvidence.length;

    if (groups.length && !comparisonGroups.length) {
      tableGroup.append(el("h3", "Computed from stored source values"));
      tableGroup.append(table(
        ["Group", "Result", "Unit", "Contributing values"],
        groups.map((group) => [
          group.keys?.length ? group.keys.map((key) => key ?? "Unknown").join(" · ") : group.column || "Selected source column",
          group.distinct_values?.length ? `${group.distinct_values.join(", ")} (${group.value} distinct)` : group.value ?? "Undefined",
          group.unit || "—",
          String(group.contributing_count ?? "—"),
        ]),
      ));
      tableGroup.append(el("p", "This is a descriptive calculation over the selected stored source column. Missing values are not treated as zero.", "note"));
      itemCount += groups.length;
    }

    comparisonGroups.forEach((group) => {
      tableGroup.append(el("h3", "Matching source rows"));
      tableGroup.append(el("p", `${group.value} matches · ${group.contributing_count} comparable rows · ${group.unknown_count} unknown`, "note"));
      if (group.comparison_rows?.length) {
        const first = group.comparison_rows[0];
        tableGroup.append(table(
          ["Row", first.left_column, "Comparison", first.right_column],
          group.comparison_rows.map((row) => [row.row, row.left, row.symbol, row.right]),
        ));
      }
      if (group.source) tableGroup.append(sourceMeta(group.source));
      itemCount += 1;
    });

    if (measurements.length) {
      tableGroup.append(el("h3", comparisonGroups.length ? "Linked measurements" : "Reported source values"));
      const visibleMeasurements = tableHasCitations
        ? citedMeasurements
        : measurements.slice(0, 10);
      const additionalMeasurements = tableHasCitations
        ? measurements.filter((item) => !itemIsCited(item, citedIds))
        : measurements.slice(visibleMeasurements.length);
      const renderMeasurements = (rows) => table(
        ["Reported row", "Metric", "Value", "Unit", "Source"],
        rows.map((item) => [item.row || "—", item.column ? `${item.column}${item.section ? ` · ${item.section}` : ""}` : "—", item.raw_token || item.value, item.unit || "—", sourceLink(item.source)]),
        { rowIds: rows.map((item) => item.id) },
      );
      if (visibleMeasurements.length) tableGroup.append(renderMeasurements(visibleMeasurements));
      if (additionalMeasurements.length) {
        const hiddenRows = el("div", undefined, "evidence-additional-table");
        hiddenRows.append(renderMeasurements(additionalMeasurements));
        uniqueSourceCrops(additionalMeasurements, "Table source preview").forEach((node) => hiddenRows.append(node));
        additional.push(hiddenRows);
      }
      uniqueSourceCrops(visibleMeasurements, "Table source preview").forEach((node) => tableGroup.append(node));
    }

    if (tableEvidence.length) {
      tableGroup.append(el("h3", "Source table evidence"));
      const visible = tableHasCitations ? citedTableEvidence : tableEvidence;
      const hidden = tableHasCitations ? tableEvidence.filter((item) => !itemIsCited(item, citedIds)) : [];
      visible.forEach((item) => tableGroup.append(renderEvidenceArticle(item, "tables", chartInfo?.status, citedIds)));
      hidden.forEach((item) => additional.push(renderEvidenceArticle(item, "tables", chartInfo?.status, citedIds)));
    }

    let extraDisclosure = null;
    if (additional.length) {
      extraDisclosure = el("details", undefined, "more-results");
      extraDisclosure.append(el("summary", `Additional table context (${additional.length} items)`));
      extraDisclosure.append(...additional);
      tableGroup.append(extraDisclosure);
    }
    specs.push({ kind: "tables", label: "Tables", count: itemCount, node: tableGroup, extraDisclosure, records: [...measurements, ...tableEvidence] });
  }

  if (chartFacts.length || chartContext.length || chartCoverage.length) {
    const chartGroup = el("section", undefined, "evidence-group");
    const chartCropUrls = new Set();
    chartGroup.dataset.evidenceKind = "charts";
    const citedChartFacts = chartFacts.filter((item) => itemIsCited(item, citedIds));
    const citedChartContext = chartContext.filter((item) => itemIsCited(item, citedIds));
    const chartHasCitations = citedChartFacts.length > 0 || citedChartContext.length > 0;
    const additional = [];
    let itemCount = chartFacts.length + chartContext.length + chartCoverage.length;
    const visibleFacts = chartHasCitations ? citedChartFacts : chartFacts;
    const hiddenFacts = chartHasCitations ? chartFacts.filter((item) => !itemIsCited(item, citedIds)) : [];

    if (chartFacts.length) {
      chartGroup.append(el("h3", "Reported chart relationships"));
      chartGroup.append(el("span", chartHasCitations ? "Cited · Stored chart metadata" : "Stored chart metadata", "evidence-kind"));
      if (visibleFacts.length) {
        chartGroup.append(table(
          ["Panel", "Category", "Series", "Relationship", "Compared with"],
          visibleFacts.map(({ chart_relation: relation }) => [
            relation.panel?.text || "—", relation.category?.text || "—", relation.left_series?.text || "—",
            ({ higher: "Higher", lower: "Lower", indistinguishable: "Too close to distinguish" })[relation.relation] || relation.relation,
            relation.right_series?.text || "—",
          ]),
          { rowIds: visibleFacts.map((item) => item.id) },
        ));
        uniqueSourceCrops(visibleFacts, "Figure source preview", chartCropUrls).forEach((node) => chartGroup.append(node));
      }
      if (hiddenFacts.length) {
        const hidden = el("div", undefined, "evidence-additional-chart");
        hidden.append(table(
          ["Panel", "Category", "Series", "Relationship", "Compared with"],
          hiddenFacts.map(({ chart_relation: relation }) => [
            relation.panel?.text || "—", relation.category?.text || "—", relation.left_series?.text || "—",
            ({ higher: "Higher", lower: "Lower", indistinguishable: "Too close to distinguish" })[relation.relation] || relation.relation,
            relation.right_series?.text || "—",
          ]),
          { rowIds: hiddenFacts.map((item) => item.id) },
        ));
        uniqueSourceCrops(hiddenFacts, "Figure source preview").forEach((node) => hidden.append(node));
        additional.push(hidden);
      }
    }

    const visibleChartContext = chartHasCitations ? citedChartContext : chartContext;
    const hiddenChartContext = chartHasCitations ? chartContext.filter((item) => !itemIsCited(item, citedIds)) : [];
    visibleChartContext.forEach((item) => chartGroup.append(renderEvidenceArticle(item, "charts", chartInfo?.status, citedIds, chartCropUrls)));
    hiddenChartContext.forEach((item) => additional.push(renderEvidenceArticle(item, "charts", chartInfo?.status, citedIds, chartCropUrls)));

    if (chartInfo?.status && chartInfo.status !== "not_required") {
      const message = ({
        metadata_only: "This answer used stored chart metadata. The original image was not needed for the requested relationship.",
        ok: "Original figure imagery was inspected for this answer.",
        unavailable: "Original image inspection was unavailable; stored source evidence remains below.",
      })[chartInfo.status] || `Chart evidence mode: ${chartInfo.status.replaceAll("_", " ")}.`;
      chartGroup.append(el("p", message, "note chart-mode-note"));
    }
    if (chartCoverage.length) {
      const coverage = details("Chart coverage and limits", chartCoverage.map((item) => item.text).filter(Boolean).join("\n\n"));
      if (chartHasCitations) additional.push(coverage);
      else chartGroup.append(coverage);
    }

    let extraDisclosure = null;
    if (additional.length) {
      extraDisclosure = el("details", undefined, "more-results");
      extraDisclosure.append(el("summary", `Additional chart context (${additional.length} items)`));
      extraDisclosure.append(...additional);
      chartGroup.append(extraDisclosure);
    }
    specs.push({ kind: "charts", label: "Charts", count: itemCount, node: chartGroup, extraDisclosure, records: chartEvidence });
  }

  if (textEvidence.length) {
    const textGroup = el("section", undefined, "evidence-group");
    textGroup.dataset.evidenceKind = "text";
    textGroup.append(el("h3", measurements.length || groups.length ? "Supporting source text" : "Source text"));
    const citedText = textEvidence.filter((item) => itemIsCited(item, citedIds));
    const visible = citedText.length ? citedText : textEvidence;
    const additional = citedText.length ? textEvidence.filter((item) => !itemIsCited(item, citedIds)) : [];
    visible.forEach((item) => textGroup.append(renderEvidenceArticle(item, "text", chartInfo?.status, citedIds)));
    let extraDisclosure = null;
    if (additional.length) {
      extraDisclosure = el("details", undefined, "more-results");
      extraDisclosure.append(el("summary", `Additional retrieved context (${additional.length} items)`));
      additional.forEach((item) => extraDisclosure.append(renderEvidenceArticle(item, "text", chartInfo?.status, citedIds)));
      textGroup.append(extraDisclosure);
    }
    specs.push({ kind: "text", label: "Text", count: textEvidence.length, node: textGroup, extraDisclosure, records: textEvidence });
  }

  const kindOrder = { tables: 0, charts: 1, text: 2 };
  const citationRank = (records = []) => {
    let rank = Infinity;
    [...citedIds].forEach((id, index) => {
      if (records.some((record) => record?.id === id || record?.member_ids?.includes?.(id))) rank = Math.min(rank, index);
    });
    return rank;
  };
  specs.sort((left, right) => citationRank(left.records) - citationRank(right.records) || kindOrder[left.kind] - kindOrder[right.kind]);
  const overview = evidenceOverview(specs);
  if (overview) {
    target.append(overview);
    specs.forEach((spec) => target.append(spec.node));
  } else target.append(el("p", "No source rows or passages were returned for this question.", "evidence-empty"));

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
  trace.querySelectorAll(".trace-item").forEach((item, index) => {
    animateIn(item, [
      { opacity: 0.35, transform: "translateY(5px)" },
      { opacity: 1, transform: "translateY(0)" },
    ], { duration: 230, delay: index * 60 });
  });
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

// This narrative is derived from the completed response, never a predicted
// live progress sequence. All substantive numbers come from execution fields.
function openWorkingDetails(tabId) {
  tab(tabId, true);
  $("working-details").scrollIntoView({ block: "start", behavior: scrollBehavior() });
}

function storyAction(label, tabId) {
  const button = el("button", label, "story-action");
  button.type = "button";
  button.addEventListener("click", () => openWorkingDetails(tabId));
  return button;
}

function storyFact(label, value, note) {
  const fact = el("div", undefined, "story-fact");
  fact.append(el("span", label), el("strong", value));
  if (note) fact.append(el("small", note));
  return fact;
}

function routeStory(id) {
  const routes = {
    N_POST: { name: "Jump to the source column", steps: ["Column index", "Matching rows", "Exact operation"],
      text: "A posting list points directly to the selected column’s records. The operator applies the requested conditions and reads the matching values." },
    N_ORDER: { name: "Use the ordered number index", steps: ["Ordered values", "Source selection", "Exact operation"],
      text: "The numeric index keeps values in order. It can shortcut a supported maximum or top-k; filters and aggregates may still need the full selected population." },
    P05: { name: "Narrow the search, then find matches", steps: ["Filter scope", "Search eligible vectors", "Fetch evidence"],
      text: "The system first selects eligible evidence by paper, region, or type, then searches those vectors by meaning." },
    P06: { name: "Search the collection, then filter", steps: ["Search all vectors", "Apply scope filters", "Fetch evidence"],
      text: "The system searches the global vector index and filters the matches. It expands retrieval when needed to satisfy the same exact ranking contract." },
  };
  if (routes[id]) return routes[id];
  const match = /^(P05|P06)_(POST|SCAN)$/.exec(id || "");
  if (match) return {
    name: match[2] === "POST" ? "Connect retrieved text to its measurements" : "Scan for measurements linked to the evidence",
    steps: [match[1] === "P05" ? "Scoped search" : "Global search", "Follow source-region links", "Fetch measurements"],
    text: `${routes[match[1]].text} ${match[2] === "POST" ? "Source-region postings" : "A reference measurement scan"} then fetch linked numbers. A source link does not establish scientific comparability.`,
  };
  return { name: id === "N_SCAN" ? "Read records using a reference scan" : "Follow the recorded execution route",
    steps: ["Stored evidence", "Source conditions", "Result"],
    text: "Inspect the recorded operation and counters below for this route’s actual work." };
}

function storyRouteDiagram(parts) {
  const diagram = el("ol", undefined, "story-route-flow");
  diagram.setAttribute("aria-label", "Order of operations in this route");
  parts.forEach((part, index) => {
    const node = el("li");
    node.append(el("span", String(index + 1).padStart(2, "0"), "flow-number"), el("strong", part));
    diagram.append(node);
  });
  return diagram;
}

function renderQueryStory(data) {
  storyObserver?.disconnect();
  storyObserver = null;
  storyScrollCleanup?.();
  storyScrollCleanup = null;
  const target = $("query-story");
  target.replaceChildren();
  const steps = data.compiled_summary?.length ? data.compiled_summary : compiledFallback(data);
  const scope = data.resolution?.compiled_scope || {};
  const kind = data.query?.kind || scope.kind || steps[0]?.kind;
  const result = data.result || {};
  const measurements = result.measurements || [];
  const evidence = (result.evidence || []).filter((item) => item.id && item.source);
  const records = [...evidence, ...measurements];
  const citedIds = citedRecordIds(data);
  const sourcePriority = [...records].sort((left, right) => Number(itemIsCited(right, citedIds)) - Number(itemIsCited(left, citedIds)));
  const papers = new Map();
  records.forEach((item) => {
    const source = item.source;
    if (source?.paper_id && !papers.has(source.paper_id)) papers.set(source.paper_id, source);
  });
  const head = el("div", undefined, "story-heading");
  const heading = el("div");
  heading.append(el("p", "Follow the reasoning", "context-label"));
  const title = el("h2", "How this answer came together");
  title.id = "story-title";
  heading.append(title, el("p", "A guided explanation of the completed request. Scroll through the decisions, then inspect the original evidence.", "story-lede"));
  head.append(heading, el("span", "Completed request · scroll to explore", "story-replay-label"));
  target.append(head);
  const shortcuts = el("div", undefined, "story-shortcuts");
  shortcuts.append(storyAction("Go straight to evidence ↗", "tab-results"), storyAction("Compare routes ↗", "tab-planner"));
  target.append(shortcuts);
  const layout = el("div", undefined, "story-layout");
  const nav = el("nav", undefined, "story-nav");
  nav.setAttribute("aria-label", "Steps in this completed request");
  nav.append(el("p", "Inside this answer", "story-nav-label"));
  const navList = el("ol");
  nav.append(navList);
  const chapters = el("div", undefined, "story-chapters");
  layout.append(nav, chapters);
  target.append(layout);
  const sections = [], links = [];
  function chapter(label, titleText, description) {
    const index = sections.length;
    const section = el("section", undefined, "story-step");
    section.id = `story-step-${index + 1}`;
    section.dataset.storyIndex = index;
    const kicker = el("p", `0${index + 1} / ${label}`, "story-kicker");
    const h = el("h3", titleText);
    h.id = `${section.id}-title`;
    h.tabIndex = -1;
    section.setAttribute("aria-labelledby", h.id);
    section.append(kicker, h, el("p", description, "story-description"));
    const row = el("li");
    const link = el("a");
    link.href = `#${section.id}`;
    link.append(el("span", `0${index + 1}`, "story-nav-number"), el("span", label));
    link.addEventListener("click", (event) => {
      event.preventDefault();
      activate(index);
      section.scrollIntoView({ block: "start", behavior: scrollBehavior() });
      h.focus({ preventScroll: true });
    });
    row.append(link);
    navList.append(row);
    chapters.append(section);
    sections.push(section);
    links.push(link);
    return section;
  }

  const interpreted = chapter("Understand", "Give the question a precise meaning",
    "Before choosing a database route, the system resolves the source, metric, conditions, and operation. A fast route cannot fix a wrongly interpreted question.");
  const question = data.query?.question;
  if (question) interpreted.append(el("blockquote", question, "story-question"));
  const scopeNames = [...new Set(steps.flatMap((step) => step.scope || []).filter((name) => typeof name === "string"))];
  const scopeName = scope.discovery_scope === "corpus" ? "Entire research collection" : scopeNames.join(" · ") || "See the compiled request";
  const facts = el("div", undefined, "story-facts");
  facts.append(storyFact("Request type", kind === "numerical" ? "Calculation or lookup" : kind === "hybrid" ? "Explanation + linked values" : "Evidence retrieval"),
    storyFact("Search / calculation scope", scopeName));
  interpreted.append(facts);
  const programs = el("div", undefined, "story-programs");
  steps.forEach((step) => programs.append(el("p", step.text || `${pretty(step.operation)} · ${pretty(step.scope)}`)));
  interpreted.append(programs, storyAction("Inspect the compiled request ↗", "tab-query"));

  const sources = chapter("Locate", "Find evidence we can point to",
    kind === "numerical" ? "The operation addresses stored source rows and columns. The calculation’s contributing population can be larger than the supporting row examples shown in the response."
      : "Meaning-based search finds candidate passages, rows, or figures. Source links lead back to the paper; a high search rank does not prove that the evidence answers every part of the question.");
  const inventory = el("div", undefined, "story-facts");
  inventory.append(storyFact("Papers in returned evidence", String(papers.size)),
    storyFact("Returned source values", String(measurements.length), "These may be examples or linked values, not the calculation’s full contributing population."));
  sources.append(inventory);
  const paperList = el("div", undefined, "story-source-list");
  [...papers.values()].slice(0, 4).forEach((source) => paperList.append(sourceLink(source)));
  sources.append(paperList);
  if (scope.discovery_scope === "corpus" && papers.size === 1) sources.append(el("p",
    "This corpus search returned evidence from only one paper. Check whether that covers the requested approaches or examples before accepting the answer.", "story-caution"));
  const passage = sourcePriority.find((item) => ["passage", "passage_context", "condition_context"].includes(item.kind) && item.text);
  if (passage) {
    const excerpt = el("figure", undefined, "story-excerpt");
    excerpt.append(el("figcaption", "A literal excerpt from retrieved evidence"),
      el("blockquote", passage.text.slice(0, 360) + (passage.text.length > 360 ? "…" : "")), sourceLink(passage.source));
    sources.append(excerpt);
  }
  const preview = sourcePriority.find((item) => item.source?.crop_url);
  if (preview) {
    const crop = sourceCrop(preview.source, "Original source crop");
    if (crop) sources.append(crop);
  }
  sources.append(storyAction("Open all retrieved evidence ↗", "tab-results"));

  const routing = chapter("Choose", "Pick a route to the same result",
    "We compare different ways to run the same request over the same sources. The planner chooses by estimated cost; it does not rotate routes to make their usage look even.");
  (data.steps || []).forEach((step, index) => {
    const route = routeStory(step.selected);
    const card = el("article", undefined, "story-route-card");
    const row = el("div", undefined, "story-route-heading");
    row.append(el("h4", route.name), el("span", step.selected, "story-route-id"));
    card.append(el("p", `Operation ${index + 1}`, "story-small-label"), row,
      el("p", route.text), storyRouteDiagram(route.steps));
    const selected = step.plans?.find((plan) => plan.id === step.selected);
    const cost = costDescription(data);
    const metrics = el("div", undefined, "story-facts");
    const estimate = hasNumber(selected?.estimated_cost_units)
      ? `${Number(selected.estimated_cost_units).toFixed(2)} ${cost.unit}` : "Not recorded";
    metrics.append(storyFact("Planner’s estimate", estimate, cost.unit === "ms" ? "Database work, not whole-request latency." : "Relative work units, not a time prediction."),
      storyFact("Selected execution", formatMs(step.observed_ms), "Observed in this request."));
    card.append(metrics);
    const comparison = data.comparisons?.find((item) => item.step === step.step);
    if (comparison) card.append(el("p", comparison.equivalent_outputs
      ? `The measured alternatives agreed on their outputs. ${comparison.fastest} was lowest in this diagnostic pass; one pass is not a stable speed ranking.`
      : "This comparison did not establish equivalent outputs for every alternative. Do not interpret its times as a same-result speed comparison.", "story-comparison"));
    routing.append(card);
  });
  routing.append(storyAction("Inspect alternatives and work counters ↗", "tab-planner"));

  const numerical = kind === "numerical";
  const executing = chapter("Execute", numerical ? "Let database code handle the numbers" : kind === "hybrid" ? "Keep the explanation connected to its numbers" : "Build the explanation from retrieved sources",
    numerical ? "The model interprets the question; deterministic operators fetch, filter, and calculate over stored values. Missing values remain missing, and decimal/rational arithmetic avoids inventing rounded inputs."
      : kind === "hybrid" ? "Search finds relevant evidence, then explicit source-region links supply related measurements. The writer receives a bounded sample; it cannot treat those examples as an exhaustive aggregate."
        : "The writer explains the retrieved evidence with source citations. Text, figure metadata, and original-image readings are different kinds of support.");
  const groups = result.analytical?.groups || [];
  if (groups.length) {
    const calculations = el("div", undefined, "story-calculations");
    groups.slice(0, 6).forEach((group) => {
      const record = el("div", undefined, "story-calculation");
      record.append(el("span", group.keys?.length ? group.keys.join(" · ") : group.column || "Selected source values"),
        el("strong", `${group.value ?? "Undefined"} ${group.unit || ""}`),
        el("small", `${group.contributing_count ?? "Unknown"} contributing values · ${pretty(group.operation || result.analytical.operation)}`));
      calculations.append(record);
    });
    executing.append(calculations);
    if (groups.length > 6) executing.append(el("p", "More calculation groups are available in the evidence view.", "note"));
  } else if (measurements.length) {
    executing.append(el("p", `${measurements.length} linked source values were returned to the application. Open the evidence to check each row, metric, unit, and source.`, "story-callout"));
  }
  const chart = data.resolution?.chart_reading;
  if (chart?.status === "metadata_only") executing.append(el("p", "This answer used stored figure labels and metadata. It did not inspect original image pixels for this request.", "story-callout"));
  else if (chart?.images?.length) executing.append(el("p", `${chart.images.length} verified source image(s) were supplied to chart reading. Approximate visual readings are not exact table measurements.`, "story-callout"));
  else if (chart?.status === "unavailable") executing.append(el("p", "Original-image reading was unavailable. Stored text or labels alone may be insufficient for a visual comparison.", "story-caution"));
  executing.append(storyAction("Inspect the source values and images ↗", "tab-results"));

  const outcome = answerOutcome(data);
  const checking = chapter("Check", "Decide what the answer actually supports",
    "Execution success, source support, completeness, and speed are separate checks. An automated review can accept supported wording while still missing a requested comparison or source.");
  const state = el("div", undefined, `story-outcome is-${outcome.tone}`);
  state.append(el("strong", outcome.title), el("p", outcome.message));
  checking.append(state);
  const answer = data.answer || {};
  const review = answer.semantic_review;
  if (answer.status === "executed_facts") checking.append(el("p", "The displayed numerical wording was rendered from executed facts, rather than having a model recompute the result.", "story-callout"));
  else if (review) checking.append(el("p", review.supported && review.answers_question
    ? "Automated review accepted the draft’s source support and requested coverage. This is a model judgment, not independent human verification."
    : "Automated review did not establish full support or coverage. Inspect the retained evidence and limitations.", "story-callout"));
  const coverage = answer.measurement_coverage;
  if (coverage?.omitted_measurements > 0) checking.append(el("p", `${coverage.included_measurements} of ${coverage.retrieved_measurements} retrieved measurements were included in the explanation packet. The remainder were not used to write this answer.`, "story-caution"));
  if (answer.provider_replayed) checking.append(el("p", "The answer wording came from the request cache. A fast repeat does not measure fresh model inference.", "story-callout"));
  (answer.limitations || []).forEach((limitation) => checking.append(el("p", limitation, "story-caution")));
  const timing = el("div", undefined, "story-facts story-timing");
  timing.append(storyFact("Whole request", formatMs(data.timing?.total_ms)),
    storyFact("Selected database routes", formatMs(result.observed_ms)),
    storyFact("Optional route comparisons", formatMs(data.timing?.alternative_comparison_ms)));
  checking.append(timing, el("p", "Database execution and optional comparisons are parts of the request, not additional time to add to its total. Source interpretation, embeddings, image reading, and answer checks can dominate the rest.", "note"),
    storyAction("Read the complete timing breakdown ↗", "tab-query"));

  let activeIndex = -1;
  function activate(index) {
    if (index === activeIndex) return;
    activeIndex = index;
    target.style.setProperty("--story-progress", String(index / Math.max(1, sections.length - 1)));
    links.forEach((link, i) => {
      if (i === index) link.setAttribute("aria-current", "step");
      else link.removeAttribute("aria-current");
    });
  }
  activate(0);
  let scrollQueued = false;
  function updateStoryPosition() {
    if (scrollQueued || $("output").hidden) return;
    scrollQueued = true;
    requestAnimationFrame(() => {
      scrollQueued = false;
      const readingLine = Math.min(180, window.innerHeight * 0.25);
      let current = 0;
      sections.forEach((section, index) => {
        if (section.getBoundingClientRect().top <= readingLine) current = index;
      });
      activate(current);
    });
  }
  window.addEventListener("scroll", updateStoryPosition, { passive: true });
  window.addEventListener("resize", updateStoryPosition, { passive: true });
  storyScrollCleanup = () => {
    window.removeEventListener("scroll", updateStoryPosition);
    window.removeEventListener("resize", updateStoryPosition);
  };
  if (typeof IntersectionObserver === "function") {
    storyObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          if (!entry.target.dataset.storySeen) {
            entry.target.dataset.storySeen = "true";
            animateIn(entry.target, [{ opacity: 0.45, transform: "translateY(15px)" }, { opacity: 1, transform: "translateY(0)" }], { duration: 380 });
            entry.target.querySelectorAll(".story-route-flow li").forEach((node, i) => animateIn(node,
              [{ opacity: 0.35, transform: "translateX(-7px)" }, { opacity: 1, transform: "translateX(0)" }], { duration: 280, delay: i * 90 }));
          }
        }
      });
      updateStoryPosition();
    }, { rootMargin: "-10% 0px -35% 0px", threshold: 0 });
    sections.forEach((section) => storyObserver.observe(section));
  }
}

function showOutput(data) {
  const wasHidden = $("output").hidden;
  const kind = data.compiled_summary?.[0]?.kind || data.resolution?.compiled_scope?.kind || data.query?.kind || "evidence";
  $("answer-kind").textContent = kind === "numerical" ? "Computed or reported values" : kind === "hybrid" ? "Linked evidence and measurements" : "Retrieved evidence";
  $("headline").textContent = data.headline || "Query completed";
  const outcome = answerOutcome(data);
  $("answer-title").textContent = outcome.title;
  $("output").dataset.answerState = outcome.tone;
  const selected = data.selected ? `Cost-selected route · ${data.selected}` : "View execution plan";
  $("route-shortcut").textContent = `${selected} · Planner`;
  $("route-shortcut").onclick = () => openWorkingDetails("tab-planner");
  showAnswer(data);
  showResults(data);
  showPlanner(data);
  showQuery(data);
  renderQueryStory(data);
  traceHasPlayed = false;
  $("output").hidden = false;
  if (wasHidden) animateIn($("output"), [
    { opacity: 0, transform: "translateY(7px)" },
    { opacity: 1, transform: "translateY(0)" },
  ], { duration: 230 });
  animateIn($("answer-copy"), [{ opacity: 0.35 }, { opacity: 1 }], { duration: 210, delay: 40 });
  animateIn($("route-shortcut"), [{ opacity: 0.35, transform: "translateY(3px)" }, { opacity: 1, transform: "translateY(0)" }], { duration: 190, delay: 85 });
  tab("tab-results");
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
  const statusClock = startQueryClock("Finding sources, executing the query, and checking the answer.");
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
      $("status").textContent = data.steps?.length
        ? "Execution stopped before an answer was available. See the returned explanation."
        : "The request needs clarification before database execution.";
      panel.scrollIntoView({ block: "center", behavior: scrollBehavior() });
      return;
    }
    showOutput(data);
    $("status").textContent = answerOutcome(data).message;
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    clearInterval(statusClock);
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
  const statusClock = startQueryClock("Running the clarified query and checking the answer.");
  $("clarification").hidden = true;
  $("submit").disabled = true;
  try {
    const data = await api("/api/run", request);
    if (data.status === "ok") {
      showOutput(data);
      $("status").textContent = answerOutcome(data).message;
    } else {
      $("clarification").replaceChildren(el("h2", data.message || "The question still needs clarification."));
      $("clarification").hidden = false;
    }
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    clearInterval(statusClock);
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
