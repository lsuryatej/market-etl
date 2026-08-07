"use strict";

/*
 * Dashboard front end
 * ====================
 * Plain fetch() against the /api/* routes in dashboard/api.py, plain DOM
 * rendering, and a small inline-SVG chart library (line chart, heatmap,
 * calibration curve) built to the dataviz skill's mark specs: 2px lines,
 * 8px end markers with a 2px surface ring, hairline recessive gridlines,
 * a legend whenever two or more series are on screen, and text that
 * always uses an ink token rather than a series color. No chart library,
 * no CDN -- this has to work fully offline.
 */

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

function fmtPct(value, digits) {
  digits = digits === undefined ? 2 : digits;
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return (value >= 0 ? "+" : "") + (value * 100).toFixed(digits) + "%";
}

function fmtNum(value, digits) {
  digits = digits === undefined ? 2 : digits;
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return Number(value).toFixed(digits);
}

function fmtSigned(value, digits) {
  digits = digits === undefined ? 2 : digits;
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return (value >= 0 ? "+" : "") + Number(value).toFixed(digits);
}

function fmtCompact(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  const abs = Math.abs(value);
  if (abs >= 1e9) return (value / 1e9).toFixed(2) + "B";
  if (abs >= 1e6) return (value / 1e6).toFixed(2) + "M";
  if (abs >= 1e3) return (value / 1e3).toFixed(1) + "K";
  return value.toFixed(0);
}

function fmtDate(iso) {
  if (!iso) return "";
  return String(iso).slice(0, 10);
}

function titleCase(key) {
  return String(key).replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

// ---------------------------------------------------------------------------
// Fetch helper
// ---------------------------------------------------------------------------

async function apiRequest(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (networkErr) {
    throw new Error("Could not reach the dashboard server. Is it still running?");
  }
  let body = null;
  try {
    body = await response.json();
  } catch (parseErr) {
    // Non-JSON error body (rare, but keep it non-fatal).
  }
  if (!response.ok) {
    const message =
      (body && (body.detail || body.error || body.message)) ||
      `Request failed with status ${response.status}`;
    throw new Error(typeof message === "string" ? message : JSON.stringify(message));
  }
  return body;
}

// ---------------------------------------------------------------------------
// State helpers: loading / error / empty
// ---------------------------------------------------------------------------

function renderLoading(container, label) {
  container.innerHTML = "";
  const el = document.createElement("div");
  el.className = "loading-state";
  el.innerHTML = `<span class="spinner" aria-hidden="true"></span><p>${label || "Running..."}</p>`;
  container.appendChild(el);
}

function renderError(container, err) {
  container.innerHTML = "";
  const el = document.createElement("div");
  el.className = "error-state";
  const message = err && err.message ? err.message : String(err);
  el.innerHTML = `<div class="error-title">Something went wrong</div><p>${escapeHtml(message)}</p>`;
  container.appendChild(el);
}

function renderEmpty(container, message, hint) {
  container.innerHTML = "";
  const el = document.createElement("div");
  el.className = "empty-state";
  el.innerHTML = `<p>${escapeHtml(message)}</p>` + (hint ? `<p class="hint">${escapeHtml(hint)}</p>` : "");
  container.appendChild(el);
}

function escapeHtml(s) {
  const div = document.createElement("div");
  div.textContent = String(s);
  return div.innerHTML;
}

function el(tag, className, html) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (html !== undefined) node.innerHTML = html;
  return node;
}

// ---------------------------------------------------------------------------
// Generic data table
// ---------------------------------------------------------------------------

/**
 * Render a list of plain objects as a scrollable, right-aligned numeric
 * table. `columns` optionally restricts and orders the fields shown;
 * `numericKeys` marks which columns get tabular-nums + red/green sign
 * coloring instead of plain text formatting.
 */
function renderTable(rows, opts) {
  opts = opts || {};
  const wrap = el("div", "table-scroll");
  if (!rows || rows.length === 0) {
    wrap.appendChild(el("p", null, "No rows."));
    return wrap;
  }
  const columns = opts.columns || Object.keys(rows[0]);
  const table = el("table", "data-table");
  const thead = el("thead");
  const headRow = el("tr");
  columns.forEach((c) => headRow.appendChild(el("th", null, escapeHtml(opts.labels && opts.labels[c] || titleCase(c)))));
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el("tbody");
  rows.forEach((row) => {
    const tr = el("tr");
    columns.forEach((c) => {
      const raw = row[c];
      const td = el("td");
      const formatter = (opts.formatters && opts.formatters[c]) || defaultCellFormat;
      td.textContent = formatter(raw, row);
      if (typeof raw === "number" && !Number.isNaN(raw)) {
        if (raw > 0 && opts.signColor && opts.signColor.includes(c)) td.classList.add("num-positive");
        if (raw < 0 && opts.signColor && opts.signColor.includes(c)) td.classList.add("num-negative");
      }
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  wrap.appendChild(table);
  return wrap;
}

function defaultCellFormat(value) {
  if (value === null || value === undefined) return "n/a";
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : value.toFixed(4);
  }
  return String(value);
}

// ---------------------------------------------------------------------------
// Stat tiles
// ---------------------------------------------------------------------------

function renderStatRow(tiles) {
  const row = el("div", "stat-row");
  tiles.forEach((tile) => {
    const t = el("div", "stat-tile");
    t.appendChild(el("div", "stat-label", escapeHtml(tile.label)));
    const valueEl = el("div", "stat-value", escapeHtml(tile.value));
    if (tile.tone === "positive") valueEl.classList.add("positive");
    if (tile.tone === "negative") valueEl.classList.add("negative");
    t.appendChild(valueEl);
    row.appendChild(t);
  });
  return row;
}

// ---------------------------------------------------------------------------
// Chart library: line chart
// ---------------------------------------------------------------------------

const SERIES_COLOR_VARS = ["--series-1", "--series-2", "--series-3"];

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/**
 * Multi-series line chart drawn as inline SVG.
 *
 * @param {{dates: string[], series: Object<string, number[]>}} data
 * @param {{labels?: Object, yFormat?: Function, height?: number}} opts
 * @returns {HTMLElement} a wrapper div (legend + svg + tooltip) ready to append
 */
function lineChart(data, opts) {
  opts = opts || {};
  const labels = opts.labels || {};
  const yFormat = opts.yFormat || ((v) => fmtCompact(v));
  const seriesNames = Object.keys(data.series).filter((k) => data.series[k] && data.series[k].length);
  const wrap = el("div", "chart-wrap");

  if (!seriesNames.length || !data.dates || !data.dates.length) {
    wrap.appendChild(el("p", null, "No data to chart."));
    return wrap;
  }

  const colors = {};
  seriesNames.forEach((name, i) => {
    colors[name] = cssVar(SERIES_COLOR_VARS[i % SERIES_COLOR_VARS.length]);
  });

  // Legend -- always present for >= 2 series per the mark spec; a single
  // series relies on the panel heading instead of a one-swatch box.
  if (seriesNames.length > 1) {
    const legend = el("div", "chart-legend");
    seriesNames.forEach((name) => {
      const item = el("div", "chart-legend-item");
      const swatch = el("span", "chart-legend-swatch");
      swatch.style.background = colors[name];
      item.appendChild(swatch);
      item.appendChild(document.createTextNode(labels[name] || titleCase(name)));
      legend.appendChild(item);
    });
    wrap.appendChild(legend);
  }

  const width = 760;
  const height = opts.height || 300;
  const padLeft = 56;
  const padRight = 16;
  const padTop = 12;
  const padBottom = 28;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const n = data.dates.length;
  let yMin = Infinity, yMax = -Infinity;
  seriesNames.forEach((name) => {
    data.series[name].forEach((v) => {
      if (v === null || v === undefined || Number.isNaN(v)) return;
      if (v < yMin) yMin = v;
      if (v > yMax) yMax = v;
    });
  });
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    wrap.appendChild(el("p", null, "No data to chart."));
    return wrap;
  }
  if (yMin === yMax) { yMin -= 1; yMax += 1; }
  const pad = (yMax - yMin) * 0.08;
  yMin -= pad;
  yMax += pad;

  const xAt = (i) => padLeft + (n === 1 ? 0 : (i / (n - 1)) * plotW);
  const yAt = (v) => padTop + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", opts.ariaLabel || "Line chart");

  // Gridlines + y-axis labels (4 bands).
  const bands = 4;
  for (let b = 0; b <= bands; b++) {
    const v = yMin + ((yMax - yMin) * b) / bands;
    const y = yAt(v);
    const line = document.createElementNS(svgNS, "line");
    line.setAttribute("x1", padLeft);
    line.setAttribute("x2", width - padRight);
    line.setAttribute("y1", y);
    line.setAttribute("y2", y);
    line.setAttribute("class", "chart-gridline");
    svg.appendChild(line);

    const text = document.createElementNS(svgNS, "text");
    text.setAttribute("x", padLeft - 8);
    text.setAttribute("y", y + 3);
    text.setAttribute("text-anchor", "end");
    text.setAttribute("class", "chart-axis-label");
    text.textContent = yFormat(v);
    svg.appendChild(text);
  }

  // Baseline.
  const baseline = document.createElementNS(svgNS, "line");
  baseline.setAttribute("x1", padLeft);
  baseline.setAttribute("x2", width - padRight);
  baseline.setAttribute("y1", padTop + plotH);
  baseline.setAttribute("y2", padTop + plotH);
  baseline.setAttribute("class", "chart-baseline");
  svg.appendChild(baseline);

  // X-axis date ticks (5 evenly spaced).
  const xTicks = 5;
  for (let t = 0; t <= xTicks; t++) {
    const idx = Math.round((t / xTicks) * (n - 1));
    const x = xAt(idx);
    const text = document.createElementNS(svgNS, "text");
    text.setAttribute("x", x);
    text.setAttribute("y", height - 8);
    text.setAttribute("text-anchor", t === xTicks ? "end" : t === 0 ? "start" : "middle");
    text.setAttribute("class", "chart-axis-label");
    text.textContent = fmtDate(data.dates[idx]);
    svg.appendChild(text);
  }

  // Series lines + end markers.
  const endLabelYs = [];
  seriesNames.forEach((name) => {
    const values = data.series[name];
    const points = [];
    for (let i = 0; i < n; i++) {
      const v = values[i];
      if (v === null || v === undefined || Number.isNaN(v)) continue;
      points.push(`${xAt(i)},${yAt(v)}`);
    }
    if (!points.length) return;

    const polyline = document.createElementNS(svgNS, "polyline");
    polyline.setAttribute("points", points.join(" "));
    polyline.setAttribute("fill", "none");
    polyline.setAttribute("stroke", colors[name]);
    polyline.setAttribute("stroke-width", "2");
    polyline.setAttribute("stroke-linejoin", "round");
    polyline.setAttribute("stroke-linecap", "round");
    svg.appendChild(polyline);

    // End marker: 8px dot with a 2px surface ring so it stays legible
    // where lines cross.
    const lastIdx = n - 1;
    const lastVal = values[lastIdx];
    if (lastVal !== null && lastVal !== undefined && !Number.isNaN(lastVal)) {
      const cx = xAt(lastIdx);
      const cy = yAt(lastVal);
      const ring = document.createElementNS(svgNS, "circle");
      ring.setAttribute("cx", cx);
      ring.setAttribute("cy", cy);
      ring.setAttribute("r", 6);
      ring.setAttribute("fill", cssVar("--surface"));
      svg.appendChild(ring);
      const dot = document.createElementNS(svgNS, "circle");
      dot.setAttribute("cx", cx);
      dot.setAttribute("cy", cy);
      dot.setAttribute("r", 4);
      dot.setAttribute("fill", colors[name]);
      svg.appendChild(dot);

      // Direct end-label, skipped (falls back to legend + tooltip) when
      // it would collide vertically with a label already placed.
      const collides = endLabelYs.some((y) => Math.abs(y - cy) < 14);
      if (!collides) {
        endLabelYs.push(cy);
        const label = document.createElementNS(svgNS, "text");
        label.setAttribute("x", cx + 8);
        label.setAttribute("y", cy + 4);
        label.setAttribute("class", "chart-axis-label");
        label.setAttribute("fill", cssVar("--ink-secondary"));
        label.textContent = yFormat(lastVal);
        svg.appendChild(label);
      }
    }
  });

  // Crosshair (hidden until hover).
  const crosshair = document.createElementNS(svgNS, "line");
  crosshair.setAttribute("y1", padTop);
  crosshair.setAttribute("y2", padTop + plotH);
  crosshair.setAttribute("class", "chart-gridline");
  crosshair.setAttribute("stroke-dasharray", "0");
  crosshair.style.opacity = "0";
  svg.appendChild(crosshair);

  wrap.appendChild(svg);

  const tooltip = el("div", "chart-tooltip");
  wrap.appendChild(tooltip);

  svg.addEventListener("mousemove", (evt) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((evt.clientX - rect.left) / rect.width) * width;
    const idx = Math.max(0, Math.min(n - 1, Math.round(((relX - padLeft) / plotW) * (n - 1))));
    const x = xAt(idx);
    crosshair.setAttribute("x1", x);
    crosshair.setAttribute("x2", x);
    crosshair.style.opacity = "1";

    let rows = "";
    seriesNames.forEach((name) => {
      const v = data.series[name][idx];
      rows += `<div class="chart-tooltip-row">
        <span class="chart-tooltip-swatch" style="background:${colors[name]}"></span>
        ${escapeHtml(labels[name] || titleCase(name))}
        <span class="chart-tooltip-value">${escapeHtml(yFormat(v))}</span>
      </div>`;
    });
    tooltip.innerHTML = `<div class="chart-tooltip-date">${escapeHtml(fmtDate(data.dates[idx]))}</div>${rows}`;
    tooltip.classList.add("is-visible");
    const leftPct = (x / width) * 100;
    tooltip.style.left = leftPct + "%";
    tooltip.style.top = "0";
  });

  svg.addEventListener("mouseleave", () => {
    crosshair.style.opacity = "0";
    tooltip.classList.remove("is-visible");
  });

  return wrap;
}

// ---------------------------------------------------------------------------
// Chart library: correlation heatmap
// ---------------------------------------------------------------------------

function hexToRgb(hex) {
  const clean = hex.replace("#", "");
  const bigint = parseInt(clean, 16);
  return [(bigint >> 16) & 255, (bigint >> 8) & 255, bigint & 255];
}

function lerpColor(hexA, hexB, t) {
  const a = hexToRgb(hexA);
  const b = hexToRgb(hexB);
  const rgb = a.map((v, i) => Math.round(v + (b[i] - v) * t));
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function diverging(value) {
  const v = Math.max(-1, Math.min(1, value));
  const mid = cssVar("--diverging-mid");
  if (v >= 0) return lerpColor(mid, cssVar("--diverging-pos"), v);
  return lerpColor(mid, cssVar("--diverging-neg"), -v);
}

function relativeLuminance(rgbString) {
  const nums = rgbString.match(/\d+/g).map(Number);
  const [r, g, b] = nums.map((c) => c / 255);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** Correlation matrix rendered as a diverging heatmap table. */
function correlationHeatmap(labels, matrix) {
  const wrap = el("div", "table-scroll");
  const table = el("table", "heatmap");
  const thead = el("thead");
  const headRow = el("tr");
  headRow.appendChild(el("th"));
  labels.forEach((l) => headRow.appendChild(el("th", null, escapeHtml(l))));
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el("tbody");
  labels.forEach((rowLabel, i) => {
    const tr = el("tr");
    tr.appendChild(el("th", null, escapeHtml(rowLabel)));
    labels.forEach((_, j) => {
      const v = matrix[i][j];
      const td = el("td", null, fmtNum(v, 2));
      const bg = diverging(v);
      td.style.background = bg;
      td.style.color = relativeLuminance(bg) > 0.55 ? cssVar("--ink") : "#fcfcfb";
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  wrap.appendChild(table);
  return wrap;
}

// ---------------------------------------------------------------------------
// Chart library: calibration curve (stated vs realized confidence)
// ---------------------------------------------------------------------------

/**
 * One small-multiple reliability chart: stated confidence (x) vs realized
 * accuracy (y) per bin, with a gray diagonal marking perfect calibration.
 * Points above the diagonal mean the analyst was underconfident in that
 * bin; below means overconfident.
 */
function calibrationChart(bins) {
  const width = 240;
  const height = 200;
  const pad = 34;
  const plot = width - pad * 2;

  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Calibration curve");

  const scale = (v) => pad + v * plot; // v in [0, 1]
  const yScale = (v) => height - pad - v * plot;

  // Axis box.
  const axisColor = cssVar("--axis");
  [0, 0.5, 1].forEach((v) => {
    const line = document.createElementNS(svgNS, "line");
    line.setAttribute("x1", pad);
    line.setAttribute("x2", width - pad);
    line.setAttribute("y1", yScale(v));
    line.setAttribute("y2", yScale(v));
    line.setAttribute("class", "chart-gridline");
    svg.appendChild(line);
  });

  // Diagonal: perfect calibration.
  const diag = document.createElementNS(svgNS, "line");
  diag.setAttribute("x1", scale(0));
  diag.setAttribute("y1", yScale(0));
  diag.setAttribute("x2", scale(1));
  diag.setAttribute("y2", yScale(1));
  diag.setAttribute("stroke", axisColor);
  diag.setAttribute("stroke-width", "1.5");
  svg.appendChild(diag);

  const color = cssVar("--series-1");
  const validBins = bins.filter((b) => b.n > 0);
  const points = validBins.map((b) => `${scale(b.stated_confidence)},${yScale(b.realized_accuracy)}`);
  if (points.length > 1) {
    const poly = document.createElementNS(svgNS, "polyline");
    poly.setAttribute("points", points.join(" "));
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", color);
    poly.setAttribute("stroke-width", "2");
    poly.setAttribute("stroke-linejoin", "round");
    poly.setAttribute("stroke-linecap", "round");
    svg.appendChild(poly);
  }
  const maxN = Math.max(...validBins.map((b) => b.n), 1);
  validBins.forEach((b) => {
    const r = 3 + 5 * Math.sqrt(b.n / maxN);
    const ring = document.createElementNS(svgNS, "circle");
    ring.setAttribute("cx", scale(b.stated_confidence));
    ring.setAttribute("cy", yScale(b.realized_accuracy));
    ring.setAttribute("r", r + 2);
    ring.setAttribute("fill", cssVar("--surface"));
    svg.appendChild(ring);
    const dot = document.createElementNS(svgNS, "circle");
    dot.setAttribute("cx", scale(b.stated_confidence));
    dot.setAttribute("cy", yScale(b.realized_accuracy));
    dot.setAttribute("r", r);
    dot.setAttribute("fill", color);
    svg.appendChild(dot);
  });

  // Axis labels.
  [0, 0.5, 1].forEach((v) => {
    const t = document.createElementNS(svgNS, "text");
    t.setAttribute("x", pad - 6);
    t.setAttribute("y", yScale(v) + 3);
    t.setAttribute("text-anchor", "end");
    t.setAttribute("class", "chart-axis-label");
    t.textContent = v.toFixed(1);
    svg.appendChild(t);

    const tx = document.createElementNS(svgNS, "text");
    tx.setAttribute("x", scale(v));
    tx.setAttribute("y", height - pad + 16);
    tx.setAttribute("text-anchor", "middle");
    tx.setAttribute("class", "chart-axis-label");
    tx.textContent = v.toFixed(1);
    svg.appendChild(tx);
  });

  return svg;
}

// ---------------------------------------------------------------------------
// Minimal markdown renderer, scoped to brief_render.render_markdown's shape
// ---------------------------------------------------------------------------

/**
 * Render exactly the subset of markdown brief_render.py produces: #/##
 * headings, "- " bullets, GFM-style pipe tables, and "---" rules. Not a
 * general markdown parser -- there is no CDN available to pull one in,
 * and the brief's own output is a small, fixed grammar.
 */
function renderBriefMarkdown(markdown) {
  const lines = markdown.split("\n");
  const html = [];
  let i = 0;
  let inList = false;

  function closeList() {
    if (inList) { html.push("</ul>"); inList = false; }
  }

  while (i < lines.length) {
    const line = lines[i];

    if (line.startsWith("# ")) {
      closeList();
      html.push(`<h1>${escapeHtml(line.slice(2))}</h1>`);
      i++;
      continue;
    }
    if (line.startsWith("## ")) {
      closeList();
      html.push(`<h2>${escapeHtml(line.slice(3))}</h2>`);
      i++;
      continue;
    }
    if (line.trim() === "---") {
      closeList();
      html.push("<hr>");
      i++;
      continue;
    }
    if (line.startsWith("- ")) {
      if (!inList) { html.push("<ul>"); inList = true; }
      html.push(`<li>${escapeHtml(line.slice(2))}</li>`);
      i++;
      continue;
    }
    if (line.startsWith("|")) {
      closeList();
      const tableLines = [];
      while (i < lines.length && lines[i].startsWith("|")) {
        tableLines.push(lines[i]);
        i++;
      }
      html.push(renderPipeTable(tableLines));
      continue;
    }
    if (line.trim() === "") {
      closeList();
      i++;
      continue;
    }
    closeList();
    html.push(`<p>${escapeHtml(line)}</p>`);
    i++;
  }
  closeList();
  return html.join("\n");
}

function renderPipeTable(tableLines) {
  const rows = tableLines
    .map((l) => l.split("|").slice(1, -1).map((c) => c.trim()))
    .filter((cells) => !cells.every((c) => /^-+$/.test(c)));
  if (!rows.length) return "";
  const [head, ...body] = rows;
  let out = '<div class="table-scroll"><table class="data-table"><thead><tr>';
  head.forEach((c) => (out += `<th>${escapeHtml(c)}</th>`));
  out += "</tr></thead><tbody>";
  body.forEach((r) => {
    out += "<tr>";
    r.forEach((c) => (out += `<td>${escapeHtml(c)}</td>`));
    out += "</tr>";
  });
  out += "</tbody></table></div>";
  return out;
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

function setupTabs() {
  const tabs = document.querySelectorAll(".tab");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => t.setAttribute("aria-selected", "false"));
      tab.setAttribute("aria-selected", "true");
      document.querySelectorAll(".panel").forEach((p) => p.classList.add("is-hidden"));
      document.getElementById(`panel-${tab.dataset.panel}`).classList.remove("is-hidden");
    });
  });
}

// ---------------------------------------------------------------------------
// Panel: Backtest
// ---------------------------------------------------------------------------

function renderBacktestResult(container, data) {
  container.innerHTML = "";

  const summary = el("div", "result-block card");
  summary.appendChild(el("h2", null, `${data.ticker} &middot; ${titleCase(data.strategy)} &middot; ${titleCase(data.mode)}`));

  const tiles = [
    { label: "Rows", value: String(data.n_rows) },
    { label: "Date range", value: `${fmtDate(data.date_start)} to ${fmtDate(data.date_end)}` },
  ];
  if (data.turnover) {
    tiles.push({ label: "Annualized turnover", value: fmtNum(data.turnover.annualized_turnover, 2) + "x" });
    tiles.push({ label: "Trades", value: String(data.turnover.n_trades) });
  }
  if (data.total_cost_drag !== null && data.total_cost_drag !== undefined) {
    tiles.push({
      label: "Total cost drag",
      value: fmtPct(data.total_cost_drag),
      tone: data.total_cost_drag < 0 ? "negative" : undefined,
    });
  }
  if (data.overfitting_gap !== undefined) {
    tiles.push({ label: "Overfitting gap (IS - OOS Sharpe)", value: fmtSigned(data.overfitting_gap, 3) });
  }
  summary.appendChild(renderStatRow(tiles));
  summary.appendChild(el("div", "notes-box", escapeHtml(data.notes || "")));
  container.appendChild(summary);

  const chartBlock = el("div", "result-block card");
  chartBlock.appendChild(el("h2", null, "Equity curve"));
  chartBlock.appendChild(
    lineChart(data.equity_curve, {
      labels: { strategy: "Strategy", buy_and_hold: "Buy and hold", strategy_with_costs: "With costs", strategy_no_costs: "No costs" },
      yFormat: (v) => "$" + fmtCompact(v),
      ariaLabel: "Equity curve: strategy versus buy and hold",
    })
  );
  container.appendChild(chartBlock);

  const tableBlock = el("div", "result-block card");
  tableBlock.appendChild(el("h2", null, "Metrics"));
  tableBlock.appendChild(
    renderTable(data.table, {
      formatters: buildBacktestFormatters(data.mode),
      signColor: ["annualized_return", "sharpe_ratio", "alpha", "delta", "total_return"],
    })
  );
  container.appendChild(tableBlock);
}

function buildBacktestFormatters(mode) {
  const pct = (v) => fmtPct(v);
  const num = (v) => fmtNum(v, 3);
  const common = {
    annualized_return: pct, total_return: pct, max_drawdown: pct,
    annualized_volatility: pct, var_95: pct, cvar_95: pct, alpha: pct,
    sharpe_ratio: num, sortino_ratio: num, calmar_ratio: num, beta: num,
    deflated_sharpe: num, probabilistic_sharpe: num, information_ratio: num,
    annualized_turnover: (v) => fmtNum(v, 2) + "x",
    total_cost_drag: pct,
    in_sample_sharpe: num, out_of_sample_sharpe: num,
    no_costs: (v, row) => (row.metric && row.metric.includes("return") ? pct(v) : row.metric === "max_drawdown" ? pct(v) : num(v)),
    with_costs: (v, row) => (row.metric && row.metric.includes("return") ? pct(v) : row.metric === "max_drawdown" ? pct(v) : num(v)),
    delta: (v, row) => (row.metric && (row.metric.includes("return") || row.metric === "max_drawdown") ? pct(v) : num(v)),
  };
  return common;
}

async function runBacktest() {
  const output = document.getElementById("bt-output");
  const ticker = document.getElementById("bt-ticker").value.trim();
  if (!ticker) { renderError(output, new Error("Enter a ticker first.")); return; }

  renderLoading(output, "Running backtest, this can take a few seconds if data needs to download...");
  const button = document.getElementById("bt-run");
  button.disabled = true;
  try {
    const data = await apiRequest("/api/backtest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ticker,
        strategy: document.getElementById("bt-strategy").value,
        cost_model: document.getElementById("bt-cost").value,
        mode: document.getElementById("bt-mode").value,
      }),
    });
    renderBacktestResult(output, data);
  } catch (err) {
    renderError(output, err);
  } finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Panel: Portfolio
// ---------------------------------------------------------------------------

function renderPortfolioResult(container, data) {
  container.innerHTML = "";
  const report = data.report;

  const summary = el("div", "result-block card");
  summary.appendChild(el("h2", null, "Risk summary"));
  const tiles = [
    { label: "Annualized return proxy: volatility", value: fmtPct(report.annualized_volatility) },
    { label: "Max drawdown", value: fmtPct(report.max_drawdown), tone: "negative" },
    { label: "VaR (95%)", value: fmtPct(report.var), tone: "negative" },
    { label: "CVaR (95%)", value: fmtPct(report.cvar), tone: "negative" },
    { label: "Effective holdings", value: fmtNum(report.effective_n, 2) },
    { label: "Mean pairwise correlation", value: fmtNum(report.mean_correlation, 2) },
  ];
  if (report.beta !== undefined) tiles.push({ label: "Beta vs benchmark", value: fmtNum(report.beta, 2) });
  summary.appendChild(renderStatRow(tiles));
  container.appendChild(summary);

  const contribBlock = el("div", "result-block card");
  contribBlock.appendChild(el("h2", null, "Top risk contributors"));
  contribBlock.appendChild(
    renderTable(data.top_risk_contributors, {
      columns: ["ticker", "contribution"],
      formatters: { contribution: (v) => fmtNum(v, 4) },
    })
  );
  container.appendChild(contribBlock);

  const heatBlock = el("div", "result-block card");
  heatBlock.appendChild(el("h2", null, "Correlation"));
  heatBlock.appendChild(correlationHeatmap(data.correlation.labels, data.correlation.matrix));
  container.appendChild(heatBlock);
}

async function runPortfolio() {
  const output = document.getElementById("pf-output");
  const tickersRaw = document.getElementById("pf-tickers").value.trim();
  const weightsRaw = document.getElementById("pf-weights").value.trim();
  if (!tickersRaw) { renderError(output, new Error("Enter at least one ticker.")); return; }

  const tickers = tickersRaw.split(",").map((s) => s.trim()).filter(Boolean);
  let weights = null;
  if (weightsRaw) {
    weights = weightsRaw.split(",").map((s) => parseFloat(s.trim()));
    if (weights.some((w) => Number.isNaN(w))) {
      renderError(output, new Error("Weights must be numbers, comma-separated."));
      return;
    }
  }

  renderLoading(output, "Computing portfolio risk...");
  const button = document.getElementById("pf-run");
  button.disabled = true;
  try {
    const data = await apiRequest("/api/portfolio", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tickers, weights }),
    });
    renderPortfolioResult(output, data);
  } catch (err) {
    renderError(output, err);
  } finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Panel: Daily brief
// ---------------------------------------------------------------------------

async function runBrief() {
  const output = document.getElementById("br-output");
  const tickersRaw = document.getElementById("br-tickers").value.trim();
  if (!tickersRaw) { renderError(output, new Error("Enter at least one ticker.")); return; }
  const tickers = tickersRaw.split(",").map((s) => s.trim()).filter(Boolean);

  renderLoading(output, "Generating brief...");
  const button = document.getElementById("br-run");
  button.disabled = true;
  try {
    const data = await apiRequest("/api/brief", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tickers }),
    });
    output.innerHTML = "";
    const block = el("div", "result-block card");
    block.appendChild(el("div", "brief-markdown", renderBriefMarkdown(data.markdown)));
    output.appendChild(block);
  } catch (err) {
    renderError(output, err);
  } finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Panel: Agent theses
// ---------------------------------------------------------------------------

function renderAgentResult(container, data) {
  container.innerHTML = "";

  if (!data.available) {
    renderEmpty(container, data.message || "No agent evaluation data available.",
      "Run scripts/agent_eval.py to generate a prediction store.");
    return;
  }
  if (!data.compare_table || !data.compare_table.length) {
    renderEmpty(container, data.message || "No resolved theses yet.");
    return;
  }

  const tableBlock = el("div", "result-block card");
  tableBlock.appendChild(el("h2", null, `Analyst comparison (${data.n_resolved} resolved theses)`));
  tableBlock.appendChild(
    renderTable(data.compare_table, {
      columns: ["analyst", "n_resolved", "directional_accuracy", "brier_score", "calibration_error", "information_coefficient", "ic_p_value"],
      formatters: {
        directional_accuracy: (v) => fmtPct(v, 1),
        brier_score: (v) => fmtNum(v, 4),
        calibration_error: (v) => fmtNum(v, 4),
        information_coefficient: (v) => fmtNum(v, 3),
        ic_p_value: (v) => fmtNum(v, 3),
      },
    })
  );
  container.appendChild(tableBlock);

  const calBlock = el("div", "result-block card");
  calBlock.appendChild(el("h2", null, "Calibration: stated confidence vs realized accuracy"));
  calBlock.appendChild(el("p", "field-hint", "Each small chart is one analyst. Points on the diagonal are well-calibrated; above it means underconfident, below means overconfident."));
  const grid = el("div");
  grid.style.display = "grid";
  grid.style.gridTemplateColumns = "repeat(auto-fill, minmax(240px, 1fr))";
  grid.style.gap = "16px";
  grid.style.marginTop = "12px";
  Object.keys(data.calibration).forEach((analyst) => {
    const cell = el("div");
    cell.appendChild(el("div", "field-hint", `<strong style="color:var(--ink)">${escapeHtml(analyst)}</strong>`));
    cell.appendChild(calibrationChart(data.calibration[analyst]));
    grid.appendChild(cell);
  });
  calBlock.appendChild(grid);
  container.appendChild(calBlock);
}

async function runAgent() {
  const output = document.getElementById("ag-output");
  renderLoading(output, "Loading prediction store...");
  const button = document.getElementById("ag-run");
  button.disabled = true;
  try {
    const db = document.getElementById("ag-db").value;
    const data = await apiRequest(`/api/agent/theses?db=${encodeURIComponent(db)}`);
    renderAgentResult(output, data);
  } catch (err) {
    renderError(output, err);
  } finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------

async function loadMeta() {
  try {
    const meta = await apiRequest("/api/meta");
    const strategySelect = document.getElementById("bt-strategy");
    strategySelect.innerHTML = "";
    meta.strategies.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = titleCase(s);
      if (s === "macd") opt.selected = true;
      strategySelect.appendChild(opt);
    });

    const hint = document.getElementById("bt-ticker-hint");
    if (meta.tickers.length) {
      hint.textContent = `Local data available for: ${meta.tickers.join(", ")}. Any other ticker downloads via yfinance.`;
    } else {
      hint.textContent = "No local Parquet files in data/ yet -- any ticker you enter will attempt a yfinance download.";
    }

    if (!meta.agent_dbs.main) {
      const opt = document.querySelector('#ag-db option[value="main"]');
      if (opt) opt.textContent += " (not found)";
    }
    if (!meta.agent_dbs.claude_pilot) {
      const opt = document.querySelector('#ag-db option[value="claude_pilot"]');
      if (opt) opt.textContent += " (not found)";
    }
  } catch (err) {
    // Meta is best-effort UI sugar (dropdown population, hints); if it
    // fails, panels still work standalone with their default values.
    const strategySelect = document.getElementById("bt-strategy");
    if (!strategySelect.options.length) {
      ["macd", "sma_ema", "sma_cross", "rsi_reversion", "bollinger_reversion", "buy_and_hold"].forEach((s) => {
        const opt = document.createElement("option");
        opt.value = s;
        opt.textContent = titleCase(s);
        strategySelect.appendChild(opt);
      });
    }
  }
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  loadMeta();
  document.getElementById("bt-run").addEventListener("click", runBacktest);
  document.getElementById("pf-run").addEventListener("click", runPortfolio);
  document.getElementById("br-run").addEventListener("click", runBrief);
  document.getElementById("ag-run").addEventListener("click", runAgent);
});
