/* PhishGuard AI - front end (no build step, no external libraries) */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 2) => (Number(x) * 100).toFixed(d) + "%";

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { const body = await res.json(); msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail); } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

/* ---------- theme ---------- */
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("pg-theme", theme); } catch (_) {}
}
(function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("pg-theme"); } catch (_) {}
  applyTheme(saved || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  $("#theme-toggle").addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
})();

/* ---------- tabs ---------- */
const VIEWS = ["scan", "bulk", "history", "models", "confidence", "guide"];
let lastScanResult = null;
let lastSensitivity = null;
let reliabilityData = null;
let reliabilityLoading = false;
let reliabilityDetailRequest = 0;
let activeReliabilityPoint = null;
function showView(name) {
  if (!VIEWS.includes(name)) name = "scan";
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
  $$(".tabs button").forEach((b) => {
    const on = b.dataset.view === name;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on);
  });
  if (location.hash.slice(1) !== name) history.replaceState(null, "", "#" + name);
  if (name === "history") loadHistory();
  if (name === "models") loadModels();
  if (name === "confidence") {
    renderConfidenceCurrent();
    loadReliability();
  }
}
$$(".tabs button").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
window.addEventListener("hashchange", () => showView(location.hash.slice(1)));

/* ---------- model picker ---------- */
let modelsMeta = null;
async function initModels() {
  try {
    modelsMeta = await api("/api/models");
    const sel = $("#model-select");
    sel.innerHTML = modelsMeta.models.map((m) => `<option value="${esc(m.slug)}">${esc(m.label)}</option>`).join("");
  } catch (e) {
    $("#status").textContent = "Could not reach the PhishGuard server: " + e.message;
    $("#status").className = "status error";
  }
}
const currentModel = () => $("#model-select").value || "random_forest";
$("#model-select").addEventListener("change", () => {
  if ($("#view-models").classList.contains("active")) loadModels();
});

/* ---------- scan ---------- */
$("#rep-check").addEventListener("change", (e) => { $("#rep-hint").hidden = !e.target.checked; });
$$(".chip").forEach((c) => c.addEventListener("click", () => {
  $("#url-input").value = c.dataset.url;
  runScan();
}));
$("#scan-form").addEventListener("submit", (e) => { e.preventDefault(); runScan(); });

async function runScan() {
  const url = $("#url-input").value.trim();
  const status = $("#status");
  if (!url) { status.className = "status error"; status.textContent = "Enter a URL to analyze."; return; }
  const btn = $("#scan-btn");
  btn.disabled = true;
  status.className = "status";
  status.innerHTML = '<span class="spinner"></span>Extracting features and computing the explanation...';
  try {
    const r = await api("/api/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url, model: currentModel(), check_reputation: $("#rep-check").checked }),
    });
    status.textContent = "";
    lastScanResult = r;
    lastSensitivity = null;
    renderResult(r);
    renderConfidenceCurrent();
  } catch (e) {
    status.className = "status error";
    status.textContent = e.message;
  } finally {
    btn.disabled = false;
  }
}

/* The scanned URL, split into parts so the user can see where they really are. */
function anatomy(url, diag) {
  const m = url.match(/^([a-z][a-z0-9+.-]*:\/\/)?([^\/?#]*)(.*)$/is);
  if (!m) return esc(url);
  const scheme = m[1] || "";
  let authority = m[2], tail = m[3] || "";
  let user = "";
  const at = authority.lastIndexOf("@");
  if (at >= 0) { user = authority.slice(0, at + 1); authority = authority.slice(at + 1); }
  const portMatch = authority.match(/:\d+$/);
  const port = portMatch ? portMatch[0] : "";
  const host = port ? authority.slice(0, -port.length) : authority;

  const reg = (diag && diag.registrable_domain) || "";
  let sub = "", main = host;
  if (reg && host.toLowerCase().endsWith(reg.toLowerCase())) {
    sub = host.slice(0, host.length - reg.length);
    main = host.slice(host.length - reg.length);
  }
  const kws = ((diag && diag.matched_keywords) || []).filter(Boolean);
  const mark = (text) => {
    const safe = esc(text);
    if (!kws.length) return safe;
    const re = new RegExp("(" + kws.map((k) => esc(k).replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "gi");
    return safe.replace(re, '<mark class="kw">$1</mark>');
  };
  return (
    (scheme ? `<span class="a-scheme${scheme.toLowerCase() === "http://" ? " bad" : ""}">${esc(scheme)}</span>` : "") +
    (user ? `<span class="a-user">${esc(user)}</span>` : "") +
    (sub ? `<span class="a-sub">${mark(sub)}</span>` : "") +
    `<span class="a-reg">${esc(main)}</span>` +
    (port ? `<span class="a-sub">${esc(port)}</span>` : "") +
    (tail ? `<span class="a-tail">${mark(tail)}</span>` : "")
  );
}

function meterHTML(r) {
  const p = r.probability_phishing * 100;
  const thr = r.threshold * 100;
  const a = Math.min(25, thr), b = Math.max(25, thr);
  return `
    <div class="meter" role="img" aria-label="Phishing probability ${p.toFixed(1)} percent, decision threshold ${thr.toFixed(0)} percent">
      <div class="zone" style="width:${a}%;background:var(--zone-ok)"></div>
      <div class="zone" style="width:${b - a}%;background:var(--zone-mid)"></div>
      <div class="zone" style="width:${100 - b}%;background:var(--zone-bad)"></div>
      <div class="thr" style="left:${thr}%">threshold ${thr.toFixed(0)}%</div>
      <div class="pin" id="pin" style="left:0%"><b>${p.toFixed(1)}%</b></div>
    </div>`;
}

function shapHTML(r) {
  const items = (r.top_features || []).slice().sort((x, y) => Math.abs(y.shap_value) - Math.abs(x.shap_value));
  if (!r.has_shap || !items.length) return '<p class="note">Feature attributions are not available for this model.</p>';
  const max = Math.max(...items.map((i) => Math.abs(i.shap_value))) || 1;
  const rows = items.map((i) => {
    const v = Number(i.shap_value);
    const w = (Math.abs(v) / max) * 50;
    const up = v >= 0;
    return `
      <div class="shap-row" title="${esc(i.description || i.feature)}">
        <div class="name">${esc(i.description || i.feature)}<small>${esc(i.feature)} = ${Number(i.feature_value).toPrecision(3).replace(/\.?0+$/, "")}</small></div>
        <div class="track"><div class="bar ${up ? "up" : "down"}" style="width:${w}%"></div></div>
        <div class="val">${v >= 0 ? "+" : ""}${v.toFixed(4)}</div>
      </div>`;
  }).join("");
  return `
    <div class="shap">
      <div class="shap-head"><div>Feature</div><div class="scale"><span>Lowers risk</span><span>Raises risk</span></div><div></div></div>
      ${rows}
    </div>`;
}

function reputationHTML(rep) {
  if (!rep) return "";
  const msg = esc(rep.message || "");
  if (rep.status === "flagged") {
    return `<p class="rep flagged">VirusTotal: ${msg} (malicious: ${esc(rep.malicious)}, suspicious: ${esc(rep.suspicious)}). This external result is separate from the model score.</p>`;
  }
  if (rep.status === "error") return `<p class="rep">VirusTotal lookup failed: ${msg} The static analysis below is still valid.</p>`;
  return `<p class="rep">VirusTotal: ${msg}</p>`;
}

function renderResult(r) {
  const d = r.diagnostics || {};
  const f = r.features || {};
  const featRows = Object.entries(f)
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([k, v]) => `<tr><td class="mono">${esc(k)}</td><td class="num mono">${esc(Number(v).toPrecision(5).replace(/\.?0+$/, ""))}</td></tr>`)
    .join("");

  $("#result").innerHTML = `
    <section class="verdict" data-verdict="${esc(r.verdict)}">
      <div>
        <h2>${esc(r.headline)}</h2>
        <p class="msg">${esc(r.message)}</p>
        <div class="anatomy" aria-label="Analyzed URL">${anatomy(r.url, d)}</div>
        <div class="legend">
          <span><i style="background:color-mix(in srgb,var(--accent) 30%,transparent)"></i>Domain that owns the page</span>
          <span><i style="background:var(--muted)"></i>Subdomain and path</span>
          <span><i style="background:var(--danger)"></i>Suspicious keyword or insecure scheme</span>
        </div>
        ${reputationHTML(r.reputation)}
      </div>
      <div class="risk-tag">${esc(r.risk.label)}</div>
    </section>

    ${r.is_uncertain ? `<p class="note warn">The phishing probability (${pct(r.probability_phishing)}) is close to the decision threshold (${(r.threshold * 100).toFixed(0)}%), falls in the uncertain zone, or lacks independent URL-structure evidence. Do not rely on this single prediction.</p>` : ""}
    ${r.scope_note ? `<p class="note">The training data mostly holds HTTPS homepage URLs for legitimate sites, so legitimate links with deep paths, query strings or plain HTTP can score higher than they deserve. Use the breakdown below to tell path length apart from real impersonation.</p>` : ""}

    <section class="block">
      <h2>Risk score</h2>
      <div class="meter-head"><span class="big">${pct(r.probability_phishing, 1)}</span><span class="lbl">probability this URL is phishing</span></div>
      ${meterHTML(r)}
      <dl class="fig-row">
        <div><dt>Phishing</dt><dd>${pct(r.probability_phishing)}</dd></div>
        <div><dt>Legitimate</dt><dd>${pct(r.probability_legitimate)}</dd></div>
        <div><dt>Model confidence</dt><dd>${pct(r.confidence)}</dd></div>
      </dl>
    </section>

    <section class="block">
      <h2>Why the model scored it this way</h2>
      <p>${esc(r.explanation_summary)}</p>
      ${shapHTML(r)}
    </section>

    <section class="block">
      <h2>Feature sensitivity</h2>
      <p>Each top SHAP feature is nudged numerically by ±10% while other feature values stay fixed. This does not edit or recreate the URL.</p>
      <div class="sensitivity-actions">
        <button class="ghost sensitivity-run" type="button">Analyze numeric sensitivity</button>
        <span class="hint">Uses the selected model and this scan's URL.</span>
      </div>
      <div id="scan-sensitivity-content"></div>
    </section>

    <section class="block">
      <h2>What was extracted from the URL</h2>
      <dl class="kv">
        <div><dt>Hostname</dt><dd class="mono">${esc(d.hostname || "n/a")}</dd></div>
        <div><dt>Registrable domain</dt><dd class="mono">${esc(d.registrable_domain || "n/a")}</dd></div>
        <div><dt>Suspicious keywords</dt><dd>${esc(Number(f.suspicious_keyword_count || 0))}${(d.matched_keywords || []).length ? ": " + esc(d.matched_keywords.join(", ")) : ""}</dd></div>
        <div><dt>Brand names mentioned</dt><dd>${esc(Number(f.brand_mention_count || 0))}${(d.detected_brands || []).length ? ": " + esc(d.detected_brands.join(", ")) + (d.is_official_brand_domain ? " (official domain)" : " (not the official domain)") : ""}</dd></div>
      </dl>
      <details>
        <summary>All ${Object.keys(f).length} numeric features</summary>
        <div class="inner">
          <input type="text" class="filter" id="feat-filter" placeholder="Filter features" aria-label="Filter features">
          <div class="table-wrap"><table><thead><tr><th>Feature</th><th class="num">Value</th></tr></thead><tbody id="feat-body">${featRows}</tbody></table></div>
        </div>
      </details>
    </section>`;

  requestAnimationFrame(() => requestAnimationFrame(() => {
    const pin = $("#pin");
    if (pin) pin.style.left = (r.probability_phishing * 100) + "%";
  }));
  const ff = $("#feat-filter");
  if (ff) ff.addEventListener("input", () => {
    const q = ff.value.toLowerCase();
    $$("#feat-body tr").forEach((tr) => { tr.hidden = !tr.textContent.toLowerCase().includes(q); });
  });
  $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
  $$("#result .sensitivity-run").forEach((button) => button.addEventListener("click", runSensitivity));
}

/* ---------- confidence lab ---------- */
function sensitivityHTML(r) {
  const rows = (r.features || []).map((item) => `
    <tr>
      <td>
        <strong>${esc(item.description || item.feature)}</strong>
        <small class="mono sensitivity-value">${esc(item.feature)} = ${Number(item.feature_value).toPrecision(4)}; numeric delta ±${Number(item.feature_value_delta).toPrecision(3)}; SHAP ${Number(item.shap_value).toFixed(4)}</small>
      </td>
      <td class="num">${pct(item.probability_phishing_minus)}</td>
      <td class="num">${pct(item.probability_phishing_plus)}</td>
      <td class="num">${pct(item.max_probability_delta)}</td>
      <td><span class="${item.fragile ? "fragile-tag" : "stable-tag"}">${item.fragile ? "Fragile" : "Stable"}</span></td>
    </tr>`).join("");
  const range = r.probability_range || [r.probability_phishing, r.probability_phishing];
  return `
    <div class="sensitivity-summary${r.fragile ? " is-fragile" : ""}">
      <strong>${r.fragile ? "Threshold-sensitive verdict" : "No threshold crossing observed"}</strong>
      <span>Phishing probability range in this numeric-only test: ${pct(range[0])}–${pct(range[1])}</span>
      <p>${esc(r.confidence_caveat)}</p>
    </div>
    <div class="table-wrap">
      <table class="sensitivity-table">
        <thead><tr><th>Top SHAP feature</th><th class="num">Probability at −10%</th><th class="num">Probability at +10%</th><th class="num">Largest movement</th><th>Status</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <p class="hint">${esc(r.method)}</p>`;
}

function renderSensitivityResult() {
  const html = lastSensitivity ? sensitivityHTML(lastSensitivity) : "";
  const scanTarget = $("#scan-sensitivity-content");
  if (scanTarget) scanTarget.innerHTML = html;
  const confidenceTarget = $("#confidence-sensitivity-content");
  if (confidenceTarget) confidenceTarget.innerHTML = html;
}

function renderConfidenceCurrent() {
  const target = $("#confidence-current");
  if (!target) return;
  if (!lastScanResult) {
    target.className = "empty";
    target.textContent = "Scan a URL first to inspect its feature sensitivity.";
    return;
  }
  target.className = "";
  target.innerHTML = `
    <div class="confidence-current-meta">
      <div><span class="hint">Currently analyzed URL</span><code>${esc(lastScanResult.url)}</code></div>
      <div><span class="hint">Model</span><strong>${esc(lastScanResult.model)}</strong></div>
      <div><span class="hint">Phishing probability</span><strong>${pct(lastScanResult.probability_phishing)}</strong></div>
    </div>
    <div class="sensitivity-actions">
      <button class="ghost sensitivity-run" type="button">Analyze numeric sensitivity</button>
      <span class="hint">Feature values only; URL text remains unchanged.</span>
    </div>
    <div id="confidence-sensitivity-content"></div>`;
  $$("#confidence-current .sensitivity-run").forEach((button) => button.addEventListener("click", runSensitivity));
  renderSensitivityResult();
}

async function runSensitivity(event) {
  if (!lastScanResult) return;
  const buttons = $$(".sensitivity-run");
  buttons.forEach((button) => { button.disabled = true; });
  const loading = '<p class="hint"><span class="spinner"></span>Measuring numeric feature sensitivity…</p>';
  ["#scan-sensitivity-content", "#confidence-sensitivity-content"].forEach((selector) => {
    const target = $(selector);
    if (target) target.innerHTML = loading;
  });
  try {
    lastSensitivity = await api("/api/sensitivity", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: lastScanResult.url, model: lastScanResult.model }),
    });
    renderSensitivityResult();
  } catch (error) {
    const message = `<p class="status error">${esc(error.message)}</p>`;
    ["#scan-sensitivity-content", "#confidence-sensitivity-content"].forEach((selector) => {
      const target = $(selector);
      if (target) target.innerHTML = message;
    });
  } finally {
    buttons.forEach((button) => { button.disabled = false; });
  }
}

function reliabilityChartHTML(data) {
  const bands = ["0-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"];
  const colors = {
    logistic_regression: "var(--warn)",
    random_forest: "var(--accent)",
    xgboost: "var(--ok)",
  };
  const x = (index) => 88 + index * 108;
  const y = (accuracy) => 205 - ((Number(accuracy) - 0.5) / 0.5) * 150;
  const lines = (data.models || []).map((model) => {
    const points = bands.map((band, index) => {
      const point = (model.points || []).find((item) => item.band === band);
      return point && point.accuracy != null && Number.isFinite(Number(point.accuracy))
        ? {
          x: x(index),
          y: y(point.accuracy),
          band,
          accuracy: Number(point.accuracy),
          count: Number(point.count),
        }
        : null;
    });
    const defined = points.filter(Boolean);
    const polyline = defined.map((point) => `${point.x},${point.y}`).join(" ");
    const marks = defined.map((point) => `
      <circle
        class="reliability-point"
        cx="${point.x}" cy="${point.y}" r="5"
        fill="${colors[model.slug] || "var(--accent)"}"
        tabindex="0" role="button"
        data-model="${esc(model.slug)}"
        data-model-label="${esc(model.label)}"
        data-band="${esc(point.band)}"
        data-accuracy="${point.accuracy}"
        data-count="${point.count}"
        aria-controls="reliability-detail-panel"
        aria-expanded="false"
        aria-pressed="false"
        aria-label="${esc(model.label)}, ${esc(point.band)} confidence band, ${pct(point.accuracy)} accuracy, ${point.count} TEST URLs">
        <title>${esc(model.label)} · ${point.band}: ${pct(point.accuracy)} (${point.count} URLs)</title>
      </circle>`).join("");
    return `<polyline points="${polyline}" fill="none" stroke="${colors[model.slug] || "var(--accent)"}" stroke-width="2.5"/>${marks}`;
  }).join("");
  const legend = (data.models || []).map((model) => `
    <span><i style="background:${colors[model.slug] || "var(--accent)"}"></i>${esc(model.label)}</span>`).join("");
  const xLabels = bands.map((band, index) => `<text x="${x(index)}" y="229" text-anchor="middle">${band}</text>`).join("");
  const yLabels = [0.5, 0.75, 1].map((value) => {
    const cy = y(value);
    return `<line x1="62" y1="${cy}" x2="540" y2="${cy}" class="chart-grid"/><text x="54" y="${cy + 4}" text-anchor="end">${Math.round(value * 100)}%</text>`;
  }).join("");
  return `
    <svg class="reliability-chart" viewBox="0 0 670 245" role="group" aria-label="Interactive accuracy by confidence band chart. Focus a point and press Enter to view TEST URLs.">
      ${yLabels}
      <line x1="62" y1="55" x2="62" y2="205" class="chart-axis"/>
      <line x1="62" y1="205" x2="650" y2="205" class="chart-axis"/>
      ${lines}${xLabels}
    </svg>
    <div class="chart-legend">${legend}</div>
    <div id="reliability-detail-panel" aria-live="polite"></div>`;
}

function renderReliability(data) {
  const body = $("#reliability-body");
  activeReliabilityPoint = null;
  reliabilityDetailRequest += 1;
  const rows = data.confidence_bands || [];
  const table = rows.map((row) => `
    <tr>
      <td>${esc(row.model_label)}</td>
      <td>${esc(row.confidence_band)}</td>
      <td class="num">${Number(row.test_count).toLocaleString()}</td>
      <td class="num">${row.accuracy == null ? "n/a" : pct(row.accuracy)}</td>
      <td class="num">${row.mean_confidence == null ? "n/a" : pct(row.mean_confidence)}</td>
    </tr>`).join("");
  const fragility = (data.fragility_by_label || []).map((model) => `
    <div class="fragility-card">
      <h3>${esc(model.model_label)}</h3>
      <dl class="kv">
        <div><dt>True legitimate, fragile</dt><dd>${pct(model.legitimate.fragile_rate)} (${Number(model.legitimate.fragile_count).toLocaleString()} / ${Number(model.legitimate.test_count).toLocaleString()})</dd></div>
        <div><dt>True phishing, fragile</dt><dd>${pct(model.phishing.fragile_rate)} (${Number(model.phishing.fragile_count).toLocaleString()} / ${Number(model.phishing.test_count).toLocaleString()})</dd></div>
      </dl>
    </div>`).join("");
  body.className = "";
  body.innerHTML = `
    <p class="hint">Fixed held-out test split: ${Number(data.test_size).toLocaleString()} labeled URLs. ${esc(data.fragile_definition)}</p>
    ${reliabilityChartHTML(data)}
    <div class="table-wrap">
      <table>
        <thead><tr><th>Model</th><th>Confidence band</th><th class="num">URLs</th><th class="num">Accuracy</th><th class="num">Mean confidence</th></tr></thead>
        <tbody>${table}</tbody>
      </table>
    </div>
    <h3 class="fragility-heading">Fragility by true label</h3>
    <div class="fragility-cards">${fragility}</div>`;
  $$("#reliability-body .reliability-point").forEach((point) => {
    const showDetails = () => {
      if (activeReliabilityPoint === point) {
        activeReliabilityPoint = null;
        reliabilityDetailRequest += 1;
        point.setAttribute("aria-expanded", "false");
        point.setAttribute("aria-pressed", "false");
        point.classList.remove("is-selected");
        $("#reliability-detail-panel")?.replaceChildren();
        return;
      }
      if (activeReliabilityPoint) {
        activeReliabilityPoint.setAttribute("aria-expanded", "false");
        activeReliabilityPoint.setAttribute("aria-pressed", "false");
        activeReliabilityPoint.classList.remove("is-selected");
      }
      activeReliabilityPoint = point;
      point.setAttribute("aria-expanded", "true");
      point.setAttribute("aria-pressed", "true");
      point.classList.add("is-selected");
      loadReliabilityDetails({
        model: point.dataset.model,
        modelLabel: point.dataset.modelLabel,
        band: point.dataset.band,
        accuracy: Number(point.dataset.accuracy),
        count: Number(point.dataset.count),
      });
    };
    point.addEventListener("click", showDetails);
    point.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        showDetails();
      }
    });
  });
}

function reliabilityDetailPanelHTML(modelLabel, band, accuracy, count, content) {
  return `
    <details class="reliability-detail-panel" open>
      <summary>${esc(modelLabel)} · ${esc(band)} confidence band</summary>
      <div class="inner">
        <dl class="kv">
          <div><dt>Accuracy</dt><dd>${pct(accuracy)}</dd></div>
          <div><dt>TEST-split URLs in band</dt><dd>${Number(count).toLocaleString()}</dd></div>
        </dl>
        ${content}
      </div>
    </details>`;
}

async function loadReliabilityDetails(point) {
  const panel = $("#reliability-detail-panel");
  if (!panel) return;
  const requestId = ++reliabilityDetailRequest;
  panel.innerHTML = reliabilityDetailPanelHTML(
    point.modelLabel,
    point.band,
    point.accuracy,
    point.count,
    '<div class="empty detail-loading"><span class="spinner"></span>Loading TEST URLs…</div>',
  );
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  try {
    const query = new URLSearchParams({ model: point.model, band: point.band });
    const result = await api("/api/reliability/detail?" + query.toString());
    if (requestId !== reliabilityDetailRequest) return;
    if (result.status === "not_generated") {
      panel.innerHTML = reliabilityDetailPanelHTML(
        point.modelLabel,
        point.band,
        point.accuracy,
        point.count,
        `<div class="empty">${esc(result.message)}</div>`,
      );
      return;
    }
    if (!result.rows.length) {
      panel.innerHTML = reliabilityDetailPanelHTML(
        point.modelLabel,
        point.band,
        point.accuracy,
        point.count,
        '<div class="empty">No TEST URLs were found for this model and confidence band.</div>',
      );
      return;
    }
    const table = `
      <p class="hint">Showing ${result.rows.length} of ${Number(point.count).toLocaleString()} matching TEST URLs.</p>
      <div class="table-wrap reliability-url-scroll">
        <table>
          <thead><tr><th>TEST URL</th><th>True label</th><th class="num">Predicted-class probability</th></tr></thead>
          <tbody>${result.rows.map((row) => `
            <tr>
              <td class="url"><code>${esc(row.url)}</code></td>
              <td>${esc(row.true_label)}</td>
              <td class="num">${pct(row.predicted_probability)}</td>
            </tr>`).join("")}</tbody>
        </table>
      </div>`;
    panel.innerHTML = reliabilityDetailPanelHTML(
      point.modelLabel,
      point.band,
      point.accuracy,
      point.count,
      table,
    );
  } catch (error) {
    if (requestId !== reliabilityDetailRequest) return;
    panel.innerHTML = reliabilityDetailPanelHTML(
      point.modelLabel,
      point.band,
      point.accuracy,
      point.count,
      `<div class="empty">${esc(error.message)}</div>`,
    );
  }
}

async function loadReliability() {
  if (reliabilityData) {
    renderReliability(reliabilityData);
    return;
  }
  if (reliabilityLoading) return;
  reliabilityLoading = true;
  const body = $("#reliability-body");
  body.className = "empty";
  body.textContent = "Loading held-out test report…";
  try {
    reliabilityData = await api("/api/reliability");
    if (reliabilityData.status === "not_generated") {
      body.className = "empty";
      body.textContent = reliabilityData.message;
      return;
    }
    renderReliability(reliabilityData);
  } catch (error) {
    body.className = "empty";
    body.textContent = error.message;
  } finally {
    reliabilityLoading = false;
  }
}

/* ---------- bulk ---------- */
let bulkRows = [];
$("#bulk-file").addEventListener("change", (e) => {
  $("#bulk-file-name").textContent = e.target.files[0] ? e.target.files[0].name : "Choose a CSV file";
});
$("#bulk-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = $("#bulk-file").files[0];
  if (!file) return;
  const status = $("#bulk-status"), btn = $("#bulk-btn");
  btn.disabled = true;
  status.className = "status";
  status.innerHTML = '<span class="spinner"></span>Scanning. Large files can take a minute.';
  $("#bulk-result").innerHTML = "";
  const form = new FormData();
  form.append("file", file);
  form.append("model", currentModel());
  try {
    const out = await api("/api/bulk", { method: "POST", body: form });
    bulkRows = out.results;
    const counts = bulkRows.reduce((a, r) => ((a[r.verdict] = (a[r.verdict] || 0) + 1), a), {});
    status.textContent = out.truncated ? `Only the first ${out.limit} URLs were scanned.` : "";
    $("#bulk-result").innerHTML = `
      <div class="stat-row">
        <div><span>Scanned</span><b>${out.count}</b></div>
        <div><span>Phishing</span><b>${counts.phishing || 0}</b></div>
        <div><span>Uncertain</span><b>${(counts.uncertain || 0) + (counts.borderline || 0)}</b></div>
        <div><span>Legitimate</span><b>${counts.legitimate || 0}</b></div>
      </div>
      <div class="toolbar"><span></span><button class="ghost" id="bulk-export" type="button">Download results as CSV</button></div>
      <div class="table-wrap"><table>
        <thead><tr><th>URL</th><th>Verdict</th><th>Risk</th><th class="num">Phishing probability</th></tr></thead>
        <tbody>${bulkRows.map((r) => `<tr><td class="url" title="${esc(r.url)}">${esc(r.url)}</td><td><span class="pill ${esc(r.verdict)}">${esc(r.verdict)}</span></td><td>${esc(r.risk)}</td><td class="num">${r.probability_phishing == null ? "n/a" : pct(r.probability_phishing)}</td></tr>`).join("")}</tbody>
      </table></div>`;
    $("#bulk-export").addEventListener("click", exportBulk);
  } catch (err) {
    status.className = "status error";
    status.textContent = err.message;
  } finally {
    btn.disabled = false;
  }
});
function exportBulk() {
  const q = (s) => '"' + String(s ?? "").replace(/"/g, '""') + '"';
  const lines = ["url,verdict,risk,phishing_probability"].concat(
    bulkRows.map((r) => [q(r.url), q(r.verdict), q(r.risk), r.probability_phishing ?? ""].join(","))
  );
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "phishguard_results.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}

/* ---------- history ---------- */
async function loadHistory() {
  const body = $("#history-body");
  try {
    const [stats, rows] = await Promise.all([api("/api/stats"), api("/api/history")]);
    $("#history-stats").innerHTML = `
      <div><span>Total scans</span><b>${stats.total}</b></div>
      <div><span>Phishing</span><b>${stats.phishing}</b></div>
      <div><span>Uncertain</span><b>${stats.uncertain}</b></div>
      <div><span>Legitimate</span><b>${stats.legitimate}</b></div>`;
    if (!rows.length) {
      body.innerHTML = '<div class="empty">No scans yet. Analyze a URL on the Scan tab and it will appear here.</div>';
      return;
    }
    body.innerHTML = `
      <div class="toolbar"><span class="hint">Select a row to scan that URL again.</span><button class="ghost" id="history-clear" type="button">Clear history</button></div>
      <div class="table-wrap"><table>
        <thead><tr><th>When</th><th>URL</th><th>Verdict</th><th class="num">Phishing probability</th><th>Model</th></tr></thead>
        <tbody>${rows.map((r) => `<tr class="click" data-url="${esc(r.url)}" tabindex="0"><td>${esc(new Date(r.created_at).toLocaleString())}</td><td class="url" title="${esc(r.url)}">${esc(r.url)}</td><td><span class="pill ${esc(r.verdict)}">${esc(r.verdict)}</span></td><td class="num">${pct(r.p_phish)}</td><td>${esc(r.model)}</td></tr>`).join("")}</tbody>
      </table></div>`;
    $$("#history-body tr.click").forEach((tr) => {
      const go = () => { $("#url-input").value = tr.dataset.url; showView("scan"); runScan(); };
      tr.addEventListener("click", go);
      tr.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
    });
    $("#history-clear").addEventListener("click", async () => {
      if (!confirm("Delete all saved scans?")) return;
      await api("/api/history", { method: "DELETE" });
      loadHistory();
    });
  } catch (e) {
    body.innerHTML = `<div class="empty">${esc(e.message)}</div>`;
  }
}

/* ---------- models ---------- */
async function loadModels() {
  const body = $("#models-body");
  try {
    if (!modelsMeta) modelsMeta = await api("/api/models");
    const tm = modelsMeta.test_metrics || {};
    const names = Object.keys(tm);
    const cols = [
      ["Threshold", "Threshold", (v) => Number(v).toFixed(2), null],
      ["Accuracy", "Accuracy", (v) => pct(v), "max"],
      ["Precision", "Precision", (v) => pct(v), "max"],
      ["Recall", "Recall", (v) => pct(v), "max"],
      ["F1_Score", "F1-score", (v) => Number(v).toFixed(4), "max"],
      ["ROC_AUC", "ROC-AUC", (v) => Number(v).toFixed(4), "max"],
      ["PR_AUC", "PR-AUC", (v) => Number(v).toFixed(4), "max"],
      ["FNR", "False negative rate", (v) => pct(v), "min"],
      ["FPR", "False positive rate", (v) => pct(v), "min"],
    ];
    const best = {};
    cols.forEach(([k, , , mode]) => {
      if (!mode || !names.length) return;
      const vals = names.map((n) => Number(tm[n][k]));
      best[k] = mode === "max" ? Math.max(...vals) : Math.min(...vals);
    });
    const table = names.length ? `
      <div class="table-wrap"><table>
        <thead><tr><th>Model</th>${cols.map((c) => `<th class="num">${c[1]}</th>`).join("")}</tr></thead>
        <tbody>${names.map((n) => `<tr><td>${esc(n)}</td>${cols.map(([k, , fmt, mode]) => {
          const isBest = mode && Number(tm[n][k]) === best[k];
          return `<td class="num${isBest ? " best" : ""}">${fmt(tm[n][k])}</td>`;
        }).join("")}</tr>`).join("")}</tbody>
      </table></div>
      <p class="hint" style="margin-top:.6rem">Green marks the best value in each column.</p>` : '<div class="empty">No evaluation metrics found in models/improved/training_config_improved.json.</div>';

    const ds = modelsMeta.dataset_stats || {};
    const n = (x) => Number(x || 0).toLocaleString();
    const split = Object.keys(ds).length ? `
      <section class="block">
        <h2>Dataset and split</h2>
        <dl class="kv">
          <div><dt>Source</dt><dd>PhiUSIIL Phishing URL Dataset</dd></div>
          <div><dt>Unique URLs after de-duplication</dt><dd>${n(ds.total_deduplicated_urls)}</dd></div>
          <div><dt>Unique hostname groups</dt><dd>${n(ds.unique_hosts)}</dd></div>
          <div><dt>Train / validation / test</dt><dd>${n(ds.train_size)} / ${n(ds.val_size)} / ${n(ds.test_size)}</dd></div>
          <div><dt>Features</dt><dd>${esc(modelsMeta.feature_count)} numeric, URL-only</dd></div>
          <div><dt>Target encoding</dt><dd>0 = legitimate, 1 = phishing</dd></div>
        </dl>
      </section>` : "";

    body.innerHTML = table + split + '<section class="block" id="active-model"></section>';
    try {
      const info = await api("/api/model-info?model=" + encodeURIComponent(currentModel()));
      $("#active-model").innerHTML = `
        <h2>Selected model</h2>
        <dl class="kv">
          <div><dt>Name</dt><dd class="mono">${esc(info.model)}</dd></div>
          <div><dt>Classes</dt><dd class="mono">${esc(JSON.stringify(info.classes))}</dd></div>
          <div><dt>Decision threshold</dt><dd>${Number(info.threshold).toFixed(2)}</dd></div>
          <div><dt>Features</dt><dd>${esc(info.feature_count)}</dd></div>
          <div><dt>SHAP explanations</dt><dd>${info.has_shap ? "Available" : "Not available"}</dd></div>
        </dl>`;
    } catch (_) { $("#active-model").remove(); }
  } catch (e) {
    body.innerHTML = `<div class="empty">${esc(e.message)}</div>`;
  }
}

/* ---------- start ---------- */
initModels().then(() => showView(location.hash.slice(1) || "scan"));
