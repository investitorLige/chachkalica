/* Alerts & false alarms page for a video eval.
 *
 * A shell over one JSON endpoint: every number on the page comes from
 * videos.services.video_analytics.report, re-asked whenever the rule changes,
 * so the rule has exactly one implementation (the tested Python one). The
 * only thing computed here is which stored boxes to draw over the player,
 * which is a filter, not a rule.
 *
 * The rule lives in the query string, so a view of the page is a link.
 */
(function () {
  "use strict";

  const root = document.getElementById("vea");
  if (!root) { return; }
  const urls = {
    data: root.dataset.dataUrl, frames: root.dataset.framesUrl,
    thumb: root.dataset.thumbUrl, stream: root.dataset.streamUrl,
    segments: root.dataset.segmentsUrl, rules: root.dataset.rulesUrl,
  };
  const $ = (id) => document.getElementById(id);

  function token(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }
  function seriesColor(slot) {
    return slot < 8 ? token("--tgc-series-" + (slot + 1), "#3987e5")
                    : token("--body-quiet-color", "#888");
  }
  function clock(seconds) {
    if (seconds == null) { return "—"; }
    const m = Math.floor(seconds / 60);
    const s = seconds - m * 60;
    return m + ":" + (s < 10 ? "0" : "") + s.toFixed(1);
  }
  function hours(h) {
    if (h == null) { return "—"; }
    return h >= 1 ? h.toFixed(2) + " h" : (h * 60).toFixed(1) + " min";
  }
  function secs(x) { return x == null ? "—" : x.toFixed(x < 10 ? 2 : 1) + " s"; }
  function pct(x) { return x == null ? "—" : (100 * x).toFixed(1) + "%"; }
  function esc(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  // ------------------------------------------------------------- state
  const query = new URLSearchParams(location.search);
  const state = {
    conf: parseFloat(query.get("conf") || root.dataset.conf),
    k: parseInt(query.get("k") || "1", 10),
    n: parseInt(query.get("n") || "1", 10),
    gap: parseFloat(query.get("gap") || "0"),
    min_area: parseFloat(query.get("min_area") || "0"),
    iou: parseFloat(query.get("iou") || "0.5"),
    classes: query.has("classes") ? query.get("classes").split(",").filter(Boolean) : null,
    clip: query.get("clip") ? parseInt(query.get("clip"), 10) : null,
    // Ground truth: whose synced labels to score against ("" = none).
    gt: query.has("gt") ? query.get("gt") : (root.dataset.gtDefault || ""),
    // Rule comparison: which k-of-n variants, and what to plot.
    variants: query.has("cmp") ? query.get("cmp") : (root.dataset.defaultVariants || ""),
    cmpMetric: query.get("cmpm") || "per_hour",
  };
  let data = null;
  let allClasses = [];

  function ruleParams() {
    const p = new URLSearchParams({
      conf: state.conf.toFixed(3), k: state.k, n: state.n,
      gap: state.gap, min_area: state.min_area,
    });
    if (Math.abs(state.iou - 0.5) > 1e-9) { p.set("iou", state.iou.toFixed(2)); }
    if (state.classes !== null) { p.set("classes", state.classes.join(",")); }
    if (state.gt) { p.set("gt", state.gt); }
    return p;
  }
  function syncUrl() {
    const p = ruleParams();
    if (state.clip !== null) { p.set("clip", state.clip); }
    if (state.variants !== (root.dataset.defaultVariants || "")) { p.set("cmp", state.variants); }
    if (state.cmpMetric !== "per_hour") { p.set("cmpm", state.cmpMetric); }
    history.replaceState(null, "", "?" + p.toString());
    // Tag analytics opens at the same match IoU the tracks are scored at.
    document.querySelectorAll("a.vea-scoring").forEach((a) => {
      const url = new URL(a.href, location.href);
      if (Math.abs(state.iou - 0.5) > 1e-9) { url.searchParams.set("iou", state.iou.toFixed(2)); }
      else { url.searchParams.delete("iou"); }
      a.href = url.toString();
    });
  }

  // ---------------------------------------------------------- controls
  const conf = $("r-conf"), k = $("r-k"), n = $("r-n"), gap = $("r-gap"), area = $("r-area");
  const iou = $("r-iou");
  const gtSelect = $("r-gt");
  conf.value = state.conf; k.value = state.k; n.value = state.n;
  gap.value = state.gap; area.value = state.min_area; iou.value = state.iou;
  gtSelect.value = state.gt;
  if (gtSelect.value !== state.gt) { state.gt = ""; }  // a name no longer offered

  function labels() {
    $("v-conf").textContent = state.conf.toFixed(2);
    $("v-gap").textContent = state.gap ? state.gap + " s" : "off";
    $("v-area").textContent = state.min_area ? (100 * state.min_area).toFixed(2) + "% of frame" : "any";
    $("v-iou").textContent = state.iou.toFixed(2);
    $("tracks-iou").textContent = state.iou.toFixed(2);
    const w = data && data.rule.window_s;
    $("v-window").textContent = state.k + " of " + state.n +
      (w != null ? " (" + w.toFixed(2) + " s window)" : "");
  }

  let timer = null;
  function changed() {
    state.conf = parseFloat(conf.value);
    state.k = Math.max(1, parseInt(k.value || "1", 10));
    state.n = Math.max(1, parseInt(n.value || "1", 10));
    state.gap = parseFloat(gap.value);
    state.min_area = parseFloat(area.value);
    state.iou = parseFloat(iou.value);
    labels();
    clearTimeout(timer);
    timer = setTimeout(load, 180);
  }
  [conf, gap, area, iou].forEach((el) => el.addEventListener("input", changed));
  [k, n].forEach((el) => el.addEventListener("change", changed));
  gtSelect.addEventListener("change", () => { state.gt = gtSelect.value; changed(); });

  function renderClasses() {
    const box = $("classes");
    if (box.dataset.built === allClasses.join(",")) { return; }
    box.dataset.built = allClasses.join(",");
    box.innerHTML = allClasses.length ? "<span>Classes:</span>" : "";
    allClasses.forEach((cls, slot) => {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = state.classes === null || state.classes.includes(cls);
      input.addEventListener("change", () => {
        const picked = [...box.querySelectorAll("input")]
          .filter((i) => i.checked).map((i) => i.dataset.cls);
        state.classes = picked.length === allClasses.length ? null : picked;
        changed();
      });
      input.dataset.cls = cls;
      const swatch = document.createElement("span");
      swatch.style.cssText = "display:inline-block;width:9px;height:9px;border-radius:2px;" +
        "margin:0 4px 0 3px;background:" + seriesColor(slot);
      label.append(input, swatch, document.createTextNode(cls));
      box.append(label);
    });
  }

  // -------------------------------------------------------------- load
  let inflight = null;
  async function load() {
    syncUrl();
    if (inflight) { inflight.abort(); }
    inflight = new AbortController();
    let resp;
    try {
      resp = await fetch(urls.data + "?" + ruleParams().toString(), { signal: inflight.signal });
    } catch (err) {
      if (err.name !== "AbortError") { $("rule-error").textContent = String(err); }
      return;
    }
    const body = await resp.json();
    if (!resp.ok) { $("rule-error").textContent = body.error || "Request failed."; return; }
    $("rule-error").textContent = "";
    data = body;
    if (!allClasses.length || data.classes.length > allClasses.length) {
      allClasses = data.classes;
    }
    labels();
    renderClasses();
    renderTiles();
    renderSweep();
    renderByClass();
    loadCompare();
    renderLabelled();
    renderClips();
    if (state.clip !== null) { renderClip(); }
  }

  // ------------------------------------------------------------- tiles
  function renderTiles() {
    const neg = data.negative;
    const others = data.clips.filter((c) => !c.negative);
    const otherAlerts = others.reduce((sum, c) => sum + c.alerts, 0);
    const tiles = [
      ["Negative footage", hours(neg.hours), neg.clips + " clip" + (neg.clips === 1 ? "" : "s")],
      ["False alarms", neg.hours ? neg.false_alarms : "—", "alert events on negative clips"],
      ["False alarms / hour", neg.per_hour == null ? "—" : neg.per_hour.toFixed(2),
       neg.hours ? "at confidence " + data.rule.conf.toFixed(2) : "mark clips negative to measure"],
      ["Alerting time on negatives", pct(neg.alert_share), "share of negative footage under an alert"],
      ["Alerts on other clips", others.length ? otherAlerts : "—",
       others.length + " unlabelled clip" + (others.length === 1 ? "" : "s")],
    ];
    const lab = data.labelled;
    if (lab) {
      const ts = lab.track_summary;
      tiles.push(
        ["Incidents caught", lab.incidents ? lab.caught + " / " + lab.incidents : "—",
         lab.incidents ? "event recall " + pct(lab.event_recall) : "no labelled incidents"],
        ["Median time to detect", secs(lab.latency.median),
         lab.latency.max == null ? "no incident caught" : "slowest " + secs(lab.latency.max)],
        ["False alarms / hour, all quiet footage", lab.all_per_hour == null ? "—" :
         lab.all_per_hour.toFixed(2), lab.all_false_alarms + " over " + hours(lab.all_quiet_hours) +
         " (negative clips + empty stretches)"]);
      // Marked incidents say when, not where: there are no tracks to score.
      if (lab.kind !== "segments") {
        tiles.push(["Tracks found", ts.tracks ? ts.found + " / " + ts.tracks : "—",
          ts.tracks ? "mean " + pct(ts.mean_recall) + " of frames · " + ts.dropouts + " dropout" +
          (ts.dropouts === 1 ? "" : "s") : "no labelled tracks"]);
      }
    }
    $("tiles").innerHTML = tiles.map(([key, value, sub]) =>
      '<div class="tile"><div class="k">' + esc(key) + '</div><div class="v">' + esc(value) +
      '</div><div class="s">' + esc(sub) + "</div></div>").join("");
  }

  // ------------------------------------------------------------- sweep
  let sweepChart = null;
  function renderSweep() {
    const wrap = $("sweep-wrap");
    if (!data.negative.hours) {
      if (sweepChart) { sweepChart.destroy(); sweepChart = null; }
      wrap.innerHTML = '<div class="tgc-status">No negative clips in this run. Mark clips that ' +
        "contain none of the target objects as negative (Videos → Mark as negative) and " +
        "re-run, or keep them in the next test set.</div>";
      return;
    }
    if (!wrap.querySelector("canvas")) { wrap.innerHTML = '<canvas id="sweep"></canvas>'; }
    if (typeof Chart === "undefined") { return; }
    const points = data.negative.sweep.map((p) => ({ x: p.conf, y: p.per_hour }));
    const current = data.negative.sweep.find((p) => Math.abs(p.conf - data.rule.conf) < 1e-6);
    const line = seriesColor(0), mark = seriesColor(1);
    const quiet = token("--body-quiet-color", "#999");
    const grid = token("--tgc-grid", "rgba(255,255,255,.08)");
    const datasets = [
      { label: "false alarms / hour", data: points, borderColor: line, backgroundColor: line,
        borderWidth: 2, pointRadius: 0, pointHoverRadius: 5, tension: 0 },
      { label: "current", data: current ? [{ x: current.conf, y: current.per_hour }] : [],
        borderColor: token("--body-bg", "#000"), backgroundColor: mark, pointRadius: 6,
        pointHoverRadius: 7, borderWidth: 2, showLine: false },
    ];
    if (sweepChart) {
      sweepChart.data.datasets = datasets;
      sweepChart.update("none");
      return;
    }
    sweepChart = new Chart(wrap.querySelector("canvas"), {
      type: "line",
      data: { datasets },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "nearest", axis: "x", intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            filter: (item) => item.datasetIndex === 0,
            callbacks: {
              title: (items) => "confidence ≥ " + items[0].parsed.x.toFixed(2),
              label: (item) => {
                const p = data.negative.sweep[item.dataIndex];
                return p.per_hour.toFixed(2) + " / hour (" + p.false_alarms + " events)";
              },
            },
          },
        },
        scales: {
          x: { type: "linear", min: data.floor, max: 1,
               title: { display: true, text: "confidence threshold", color: quiet },
               ticks: { color: quiet }, grid: { color: grid } },
          y: { beginAtZero: true,
               title: { display: true, text: "false alarms per hour", color: quiet },
               ticks: { color: quiet }, grid: { color: grid } },
        },
        onClick: (_evt, elements) => {
          const hit = elements.find((e) => e.datasetIndex === 0);
          if (!hit) { return; }
          conf.value = data.negative.sweep[hit.index].conf;
          changed();
        },
      },
    });
  }

  // ---------------------------------------------------------- by class
  function renderByClass() {
    const entries = Object.entries(data.negative.by_class);
    const box = $("by-class");
    if (!data.negative.hours) { box.innerHTML = '<div class="empty">No negative clips.</div>'; return; }
    if (!entries.length) { box.innerHTML = '<div class="empty">No false alarms under this rule.</div>'; return; }
    const max = Math.max(...entries.map(([, v]) => v));
    box.innerHTML = entries.map(([cls, count]) => {
      const slot = allClasses.indexOf(cls);
      const perHour = data.negative.hours ? (count / data.negative.hours).toFixed(2) : "—";
      return '<div style="display:grid;grid-template-columns:110px 1fr 120px;gap:8px;' +
        'align-items:center;font-size:12px;margin:4px 0" title="' + esc(cls) + ": " + count +
        ' events">' +
        '<span style="color:var(--body-fg)">' + esc(cls) + "</span>" +
        '<span style="height:12px;border-radius:0 4px 4px 0;background:' + seriesColor(slot) +
        ";width:" + (100 * count / max).toFixed(1) + '%"></span>' +
        '<span style="color:var(--body-quiet-color);font-variant-numeric:tabular-nums">' +
        count + " · " + perHour + " / h</span></div>";
    }).join("");
  }

  // --------------------------------------------------- rule comparison
  // Its own endpoint: a sweep per variant costs several times the main report,
  // so it is fetched after the page has drawn and never holds it up.
  const cmpInput = $("cmp-variants"), cmpMetric = $("cmp-metric");
  cmpInput.value = state.variants;
  cmpMetric.value = state.cmpMetric;
  if (cmpMetric.value !== state.cmpMetric) { state.cmpMetric = "per_hour"; cmpMetric.value = "per_hour"; }
  let cmpData = null, cmpChart = null, cmpInflight = null, cmpKey = null;

  async function loadCompare() {
    const p = ruleParams();
    p.set("variants", state.variants);
    const key = p.toString();
    if (key === cmpKey && cmpData) { renderCompare(); return; }
    cmpKey = key;
    if (cmpInflight) { cmpInflight.abort(); }
    cmpInflight = new AbortController();
    $("cmp-status").textContent = "computing…";
    let resp;
    try {
      resp = await fetch(urls.rules + "?" + key, { signal: cmpInflight.signal });
    } catch (err) {
      if (err.name !== "AbortError") { $("cmp-error").textContent = String(err); }
      return;
    }
    const body = await resp.json();
    if (!resp.ok) {
      $("cmp-error").textContent = body.error || "Request failed.";
      $("cmp-status").textContent = "";
      cmpKey = null;
      return;
    }
    $("cmp-error").textContent = "";
    cmpData = body;
    renderCompare();
  }

  function variantLabel(v) {
    return v.k + " of " + v.n + (v.window_s != null ? " (" + v.window_s.toFixed(2) + " s)" : "") +
      (v.gap ? ", gap " + v.gap + " s" : "");
  }

  const CMP_AXES = {
    per_hour: { x: "conf", y: (p) => p.per_hour, yTitle: "false alarm events per hour" },
    alert_share: { x: "conf", y: (p) => p.alert_share == null ? null : 100 * p.alert_share,
                   yTitle: "% of quiet footage spent alerting" },
    recall: { x: "conf", y: (p) => p.event_recall, yTitle: "incidents caught", share: true },
    roc: { x: "per_hour", y: (p) => p.event_recall, yTitle: "incidents caught", share: true },
  };

  function renderCompare() {
    const wrap = $("cmp-wrap");
    const d = cmpData;
    const needsTruth = state.cmpMetric === "recall" || state.cmpMetric === "roc";
    [...cmpMetric.options].forEach((o) => {
      o.disabled = (o.value === "recall" || o.value === "roc") && !d.has_truth;
    });
    let problem = null;
    if (!d.clips) {
      problem = "Nothing to score: mark clips negative, or pick a ground truth above.";
    } else if (needsTruth && !d.has_truth) {
      problem = "Pick a ground truth above to see incidents caught.";
    } else if (needsTruth && !d.variants[0].incidents) {
      problem = "No labelled incidents under these classes.";
    }
    const cur = d.variants[0];
    $("cmp-status").textContent = problem ? "" : d.clips + " clip" + (d.clips === 1 ? "" : "s") +
      " · " + hours(cur.quiet_hours) + " quiet footage" +
      (d.has_truth ? " · " + cur.incidents + " incidents" : "");
    if (problem) {
      if (cmpChart) { cmpChart.destroy(); cmpChart = null; }
      wrap.innerHTML = '<div class="tgc-status">' + esc(problem) + "</div>";
      return;
    }
    if (!wrap.querySelector("canvas")) { wrap.innerHTML = '<canvas id="cmp"></canvas>'; }
    if (typeof Chart === "undefined") { return; }
    const axes = CMP_AXES[state.cmpMetric];
    const quiet = token("--body-quiet-color", "#999");
    const grid = token("--tgc-grid", "rgba(255,255,255,.08)");
    const ruleConf = data ? data.rule.conf : state.conf;
    const datasets = d.variants.map((v, i) => {
      const color = seriesColor(i);
      return {
        label: variantLabel(v) + (v.current ? " — current" : ""),
        variant: v,
        data: v.points.map((p) => ({ x: axes.x === "conf" ? p.conf : p.per_hour, y: axes.y(p), p })),
        borderColor: color, backgroundColor: color,
        borderWidth: v.current ? 3 : 1.5,
        pointRadius: (ctx) => (v.current && ctx.raw && Math.abs(ctx.raw.p.conf - ruleConf) < 1e-6 ? 6
                               : axes.x === "conf" ? 0 : 2),
        pointHoverRadius: 6, tension: 0, spanGaps: false,
      };
    });
    const xScale = axes.x === "conf"
      ? { type: "linear", min: cmpFloor(), max: 1,
          title: { display: true, text: "confidence threshold", color: quiet } }
      : { type: "linear", beginAtZero: true,
          title: { display: true, text: "false alarm events per hour", color: quiet } };
    const yScale = axes.share
      ? { min: 0, max: 1, title: { display: true, text: axes.yTitle, color: quiet },
          ticks: { color: quiet, callback: (val) => Math.round(val * 100) + "%" } }
      : { beginAtZero: true, title: { display: true, text: axes.yTitle, color: quiet },
          ticks: { color: quiet } };
    xScale.ticks = { color: quiet };
    xScale.grid = { color: grid };
    yScale.grid = { color: grid };
    if (cmpChart) { cmpChart.destroy(); }
    cmpChart = new Chart(wrap.querySelector("canvas"), {
      type: "line",
      data: { datasets },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: axes.x === "conf" ? { mode: "nearest", axis: "x", intersect: false }
                                       : { mode: "nearest", intersect: false },
        plugins: {
          legend: { display: true, labels: { color: token("--body-fg", "#ddd"), boxWidth: 14 } },
          tooltip: {
            callbacks: {
              title: (items) => "confidence ≥ " + items[0].raw.p.conf.toFixed(2),
              label: (item) => {
                const p = item.raw.p;
                let text = variantLabel(item.dataset.variant) + ": " +
                  (p.per_hour == null ? "—" : p.per_hour.toFixed(2)) + " false alarms / h (" +
                  p.false_alarms + ") · " + pct(p.alert_share) + " of quiet time in false alarms";
                if (d.has_truth && p.event_recall != null) {
                  text += " · " + pct(p.event_recall) + " caught";
                }
                return text;
              },
            },
          },
        },
        scales: { x: xScale, y: yScale },
        onClick: (_evt, elements) => {
          const hit = elements[0];
          if (!hit) { return; }
          const v = d.variants[hit.datasetIndex];
          const p = v.points[hit.index];
          k.value = v.k; n.value = v.n; gap.value = v.gap; conf.value = p.conf;
          changed();
        },
      },
    });
  }
  function cmpFloor() { return data ? data.floor : parseFloat(root.dataset.floor || "0"); }

  let cmpTimer = null;
  cmpInput.addEventListener("input", () => {
    state.variants = cmpInput.value;
    syncUrl();
    clearTimeout(cmpTimer);
    cmpTimer = setTimeout(loadCompare, 500);
  });
  cmpMetric.addEventListener("change", () => {
    state.cmpMetric = cmpMetric.value;
    syncUrl();
    if (cmpData) { renderCompare(); }
  });

  // ------------------------------------------------------- labelled
  let rocChart = null;
  function renderLabelled() {
    const lab = data.labelled;
    $("labelled-cards").style.display = lab ? "" : "none";
    if (!lab) {
      if (rocChart) { rocChart.destroy(); rocChart = null; }
      return;
    }
    renderRoc(lab);
    $("tracks").closest(".tgc-card").style.display = lab.kind === "segments" ? "none" : "";
    if (lab.kind !== "segments") { renderTracks(lab); }
  }

  function renderRoc(lab) {
    const wrap = $("roc-wrap");
    if (!lab.incidents || lab.all_quiet_hours <= 0) {
      if (rocChart) { rocChart.destroy(); rocChart = null; }
      wrap.innerHTML = '<div class="tgc-status">Needs at least one labelled incident and ' +
        "some quiet footage to draw.</div>";
      return;
    }
    if (!wrap.querySelector("canvas")) { wrap.innerHTML = '<canvas id="roc"></canvas>'; }
    if (typeof Chart === "undefined") { return; }
    const points = lab.operating.map((p) => ({ x: p.per_hour, y: p.event_recall, conf: p.conf }));
    const current = lab.operating.find((p) => Math.abs(p.conf - data.rule.conf) < 1e-6);
    const line = seriesColor(0), mark = seriesColor(1);
    const quiet = token("--body-quiet-color", "#999");
    const grid = token("--tgc-grid", "rgba(255,255,255,.08)");
    const datasets = [
      { label: "catch rate", data: points, borderColor: line, backgroundColor: line,
        borderWidth: 2, pointRadius: 3, pointHoverRadius: 6, tension: 0 },
      { label: "current", data: current ? [{ x: current.per_hour, y: current.event_recall }] : [],
        borderColor: token("--body-bg", "#000"), backgroundColor: mark, pointRadius: 7,
        pointHoverRadius: 8, borderWidth: 2, showLine: false },
    ];
    if (rocChart) {
      rocChart.data.datasets = datasets;
      rocChart.update("none");
      return;
    }
    rocChart = new Chart(wrap.querySelector("canvas"), {
      type: "line",
      data: { datasets },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "nearest", intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            filter: (item) => item.datasetIndex === 0,
            callbacks: {
              title: (items) => "confidence ≥ " + data.labelled.operating[items[0].dataIndex].conf.toFixed(2),
              label: (item) => {
                const p = data.labelled.operating[item.dataIndex];
                return pct(p.event_recall) + " caught · " + p.per_hour.toFixed(2) +
                  " false alarms / h · median " + secs(p.median_latency) + " to detect";
              },
            },
          },
        },
        scales: {
          x: { type: "linear", beginAtZero: true,
               title: { display: true, text: "false alarms per hour", color: quiet },
               ticks: { color: quiet }, grid: { color: grid } },
          y: { min: 0, max: 1,
               title: { display: true, text: "incidents caught", color: quiet },
               ticks: { color: quiet, callback: (v) => Math.round(v * 100) + "%" },
               grid: { color: grid } },
        },
        onClick: (_evt, elements) => {
          const hit = elements.find((e) => e.datasetIndex === 0);
          if (!hit) { return; }
          conf.value = data.labelled.operating[hit.index].conf;
          changed();
        },
      },
    });
  }

  // ------------------------------------------------------ sortable tables
  // Each column: [label, sortValue(row) | null, cellHtml(row), numeric?]. Sort state lives
  // per table; null key keeps the server's order (worst tracks first, clips as listed).
  const sorts = { tracks: { key: null, dir: 1 }, clips: { key: null, dir: 1 } };

  function sortRows(rows, cols, sort) {
    if (sort.key === null) { return rows.slice(); }
    const get = cols[sort.key][1];
    return rows.map((r, i) => [r, i]).sort((a, b) => {
      const x = get(a[0]), y = get(b[0]);
      // Missing values sink to the bottom whichever way the column is sorted.
      if (x == null || y == null) { return x == null && y == null ? a[1] - b[1] : x == null ? 1 : -1; }
      const c = typeof x === "string" ? x.localeCompare(y, undefined, { numeric: true }) : x - y;
      return c * sort.dir || a[1] - b[1];
    }).map((p) => p[0]);
  }

  function tableHead(cols, sort) {
    return "<thead><tr>" + cols.map((c, i) => {
      const on = sort.key === i;
      return "<th" + (c[1] ? ' data-sort="' + i + '"' : "") +
        ' class="' + (c[3] ? "num" : "") + (on ? " sorted" : "") + '"' +
        (on ? ' aria-sort="' + (sort.dir > 0 ? "ascending" : "descending") + '"' : "") + ">" +
        c[0] + (on ? (sort.dir > 0 ? " ▲" : " ▼") : "") + "</th>";
    }).join("") + "</tr></thead>";
  }

  function bindSort(table, cols, sort, rerender) {
    table.querySelectorAll("th[data-sort]").forEach((th) =>
      th.addEventListener("click", () => {
        const i = parseInt(th.dataset.sort, 10);
        // First click: text ascending, numbers descending; second flips; third resets.
        const first = cols[i][3] ? -1 : 1;
        if (sort.key !== i) { sort.key = i; sort.dir = first; }
        else if (sort.dir === first) { sort.dir = -first; }
        else { sort.key = null; sort.dir = 1; }
        rerender();
      }));
  }

  // ------------------------------------------------------------- tracks
  const trackCols = [
    ["track", (t) => t.clip + " #" + String(t.number).padStart(6, "0"),
      (t) => esc(t.clip) + " #" + t.number],
    ["class", (t) => t.label, (t) => esc(t.label)],
    ["on screen", (t) => t.visible_s, (t) => secs(t.visible_s), true],
    ["frames found", (t) => t.recall, (t) => pct(t.recall), true],
    ["first found after", (t) => t.time_to_detect == null ? Infinity : t.time_to_detect,
      (t) => t.time_to_detect == null ? "never" : secs(t.time_to_detect), true],
    ["dropouts", (t) => t.dropouts, (t) => t.dropouts, true],
    ["longest miss", (t) => t.longest_miss_s, (t) => secs(t.longest_miss_s), true],
  ];

  function renderTracks(lab) {
    const table = $("tracks");
    const rows = sortRows(lab.tracks, trackCols, sorts.tracks).map((t) =>
      '<tr data-clip="' + t.video_id + '" data-t="' + t.first_seen + '" style="cursor:pointer">' +
      trackCols.map((c) => "<td" + (c[3] ? ' class="num"' : "") + ">" + c[2](t) + "</td>").join("") +
      "</tr>").join("");
    table.innerHTML = tableHead(trackCols, sorts.tracks) + "<tbody>" +
      (rows || '<tr><td colspan="7" class="empty">No labelled tracks of these classes.</td></tr>') +
      "</tbody>";
    bindSort(table, trackCols, sorts.tracks, () => renderTracks(lab));
    table.querySelectorAll("tr[data-clip]").forEach((tr) =>
      tr.addEventListener("click", async () => {
        state.clip = parseInt(tr.dataset.clip, 10);
        syncUrl();
        renderClips();
        await renderClip();
        seekTo(parseFloat(tr.dataset.t));
        $("clip-detail").scrollIntoView({ behavior: "smooth", block: "start" });
      }));
  }

  // ------------------------------------------------------------- clips
  function clipCols() {
    const kind = (c) => c.negative ? "negative" : c.incidents ? "labelled" : "unlabelled";
    const cols = [
      ["clip", (c) => c.name, (c) => esc(c.name)],
      ["ground truth", kind, kind],
      ["duration", (c) => c.duration_s, (c) => clock(c.duration_s), true],
      ["frames scored", (c) => c.frames_scored,
        (c) => c.frames_scored + (c.errors ? " (" + c.errors + " failed)" : ""), true],
      ["alerts", (c) => c.alerts, (c) => c.alerts, true],
      ["alerts / hour", (c) => c.alerts_per_hour,
        (c) => c.alerts_per_hour == null ? "—" : c.alerts_per_hour.toFixed(2), true],
      ["false alarms / hour", (c) => c.false_alarms_per_hour,
        (c) => c.false_alarms_per_hour == null ? "—" : c.false_alarms_per_hour.toFixed(2) +
          ' <span style="color:var(--body-quiet-color)">(' + c.false_alarms + ")</span>", true],
      ["time alerting", (c) => c.alert_share, (c) => pct(c.alert_share), true],
    ];
    if (data.labelled) {
      cols.push(["incidents caught",
        (c) => c.incidents && c.incidents.length ?
          c.incidents.filter((i) => i.caught).length / c.incidents.length : null,
        (c) => c.incidents ? c.incidents.filter((i) => i.caught).length + " / " +
          c.incidents.length : "—", true]);
    }
    return cols;
  }

  function renderClips() {
    const table = $("clips");
    const cols = clipCols();
    // The incidents column comes and goes with ground truth; drop a sort on it when gone.
    if (sorts.clips.key !== null && sorts.clips.key >= cols.length) { sorts.clips.key = null; }
    const rows = sortRows(data.clips, cols, sorts.clips).map((c) =>
      '<tr data-clip="' + c.video_id + '"' + (c.video_id === state.clip ? ' class="sel"' : "") +
      ' style="cursor:pointer">' +
      cols.map((col) => "<td" + (col[3] ? ' class="num"' : "") + ">" + col[2](c) + "</td>").join("") +
      "</tr>").join("");
    table.innerHTML = tableHead(cols, sorts.clips) + "<tbody>" +
      (rows || '<tr><td colspan="9" class="empty">No clips scored yet.</td></tr>') + "</tbody>";
    bindSort(table, cols, sorts.clips, renderClips);
    table.querySelectorAll("tr[data-clip]").forEach((tr) =>
      tr.addEventListener("click", () => {
        state.clip = parseInt(tr.dataset.clip, 10);
        syncUrl();
        renderClips();
        renderClip();
        $("clip-detail").scrollIntoView({ behavior: "smooth", block: "start" });
      }));
  }

  // ------------------------------------------------------ clip detail
  const player = $("player"), overlay = $("overlay");
  const framesCache = new Map();
  let clipFrames = null;
  let shownClip = null;

  // A clip just switched to has no duration yet; a seek before its metadata
  // arrives is dropped by some browsers, so it waits for it.
  function seekTo(t) {
    if (player.readyState >= 1) { player.currentTime = t; return; }
    player.addEventListener("loadedmetadata", () => { player.currentTime = t; }, { once: true });
  }

  function currentClip() { return data.clips.find((c) => c.video_id === state.clip) || null; }

  async function renderClip() {
    const clip = currentClip();
    if (!clip) { $("clip-detail").style.display = "none"; return; }
    $("clip-detail").style.display = "";
    $("cd-title").textContent = clip.name + (clip.negative ? " — negative: every alert is a false alarm" : "");
    $("cd-end").textContent = clock(clip.duration_s);
    $("cd-mark").href = urls.segments.replace("/0/", "/" + clip.video_id + "/");
    drawStrip(clip);
    renderEvents(clip);
    if (shownClip !== clip.video_id) {
      shownClip = clip.video_id;
      player.src = urls.stream + "?video=" + clip.video_id;
      clipFrames = null;
      if (!framesCache.has(clip.video_id)) {
        const resp = await fetch(urls.frames + "?video=" + clip.video_id);
        framesCache.set(clip.video_id, await resp.json());
      }
      if (shownClip === clip.video_id) { clipFrames = framesCache.get(clip.video_id); }
    }
    drawOverlay();
  }

  function drawStrip(clip) {
    const svg = $("strip-svg");
    const span = clip.duration_s || 1;
    const x = (t) => (1000 * t / span).toFixed(2);
    const y = (c) => (100 - 96 * c).toFixed(2);
    const parts = [];
    clip.events.forEach((e) => parts.push(
      '<rect class="ev" x="' + x(e.start) + '" y="0" height="100" width="' +
      Math.max(1.5, 1000 * (e.end - e.start) / span).toFixed(2) + '"></rect>'));
    (clip.incidents || []).forEach((i) => parts.push(
      '<rect class="' + (i.caught ? "inc-hit" : "inc-miss") + '" x="' + x(i.start) +
      '" y="0" height="7" width="' + Math.max(1.5, 1000 * (i.end - i.start) / span).toFixed(2) +
      '"></rect>'));
    clip.error_times.forEach((t) => parts.push(
      '<line class="err" vector-effect="non-scaling-stroke" x1="' + x(t) + '" x2="' + x(t) +
      '" y1="92" y2="100"></line>'));
    if (clip.timeline.length) {
      const d = clip.timeline.map((p, i) => (i ? "L" : "M") + x(p[0]) + " " + y(p[1])).join("");
      parts.push('<path class="peak" vector-effect="non-scaling-stroke" d="' + d + '"></path>');
    }
    parts.push('<line class="thr" vector-effect="non-scaling-stroke" x1="0" x2="1000" y1="' +
      y(data.rule.conf) + '" y2="' + y(data.rule.conf) + '"></line>');
    parts.push('<line class="cursor" id="strip-cursor" vector-effect="non-scaling-stroke" ' +
      'x1="0" x2="0" y1="0" y2="100" style="display:none"></line>');
    svg.innerHTML = parts.join("");
  }

  const strip = $("strip"), tip = $("strip-tip");
  function stripTime(evt) {
    const clip = currentClip();
    const rect = strip.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width));
    return { clip, t: frac * (clip ? clip.duration_s : 0), px: evt.clientX - rect.left };
  }
  strip.addEventListener("mousemove", (evt) => {
    const { clip, t, px } = stripTime(evt);
    if (!clip || !clip.timeline.length) { return; }
    let best = clip.timeline[0];
    for (const p of clip.timeline) {
      if (Math.abs(p[0] - t) < Math.abs(best[0] - t)) { best = p; }
    }
    const inEvent = clip.events.find((e) => t >= e.start && t <= e.end);
    const inIncident = (clip.incidents || []).find((i) => t >= i.start && t <= i.end);
    tip.textContent = clock(best[0]) + " · peak " + best[1].toFixed(2) +
      (inEvent ? " · alert (" + inEvent.classes.join(", ") + ")" : "") +
      (inIncident ? " · labelled " + inIncident.classes.join(", ") +
        (inIncident.caught ? " (caught after " + secs(inIncident.latency) + ")" : " (missed)") : "");
    tip.style.display = "block";
    tip.style.left = Math.min(px + 10, strip.clientWidth - tip.offsetWidth) + "px";
    tip.style.top = "-26px";
  });
  strip.addEventListener("mouseleave", () => { tip.style.display = "none"; });
  strip.addEventListener("click", (evt) => {
    const { t } = stripTime(evt);
    player.currentTime = t;
  });

  function renderEvents(clip) {
    const box = $("events");
    if (!clip.events.length) {
      box.innerHTML = '<div class="empty">No alerts on this clip under the current rule.</div>';
      return;
    }
    const rule = ruleParams();
    box.innerHTML = clip.events.map((e, i) => {
      const p = new URLSearchParams(rule);
      p.set("video", clip.video_id);
      p.set("f", e.peak_f);
      return '<div class="event" data-start="' + e.start + '">' +
        '<img loading="lazy" alt="" src="' + urls.thumb + "?" + p.toString() + '">' +
        '<div class="cap"><b>#' + (i + 1) + "</b> " + clock(e.start) + " – " + clock(e.end) +
        ' <span class="q">(' + (e.end - e.start).toFixed(1) + " s)</span><br>" +
        esc(e.classes.join(", ") || "—") + ' <span class="q">· peak ' + e.peak.toFixed(2) +
        "</span></div></div>";
    }).join("");
    box.querySelectorAll(".event").forEach((el) => el.addEventListener("click", () => {
      player.currentTime = Math.max(0, parseFloat(el.dataset.start) - 1);
      player.play();
      player.scrollIntoView({ behavior: "smooth", block: "center" });
    }));
  }

  // ----------------------------------------------------------- overlay
  function frameAt(t) {
    // The last scored frame at or before t, if it is still current.
    const frames = clipFrames && clipFrames.frames;
    if (!frames || !frames.length) { return null; }
    let lo = 0, hi = frames.length - 1;
    if (t < frames[0][0]) { return null; }
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (frames[mid][0] <= t) { lo = mid; } else { hi = mid - 1; }
    }
    return t - frames[lo][0] <= clipFrames.interval * 1.5 + 0.05 ? frames[lo] : null;
  }

  function drawOverlay() {
    const dpr = window.devicePixelRatio || 1;
    const w = overlay.clientWidth, h = overlay.clientHeight;
    if (overlay.width !== Math.round(w * dpr)) { overlay.width = Math.round(w * dpr); }
    if (overlay.height !== Math.round(h * dpr)) { overlay.height = Math.round(h * dpr); }
    const ctx = overlay.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const clip = currentClip();
    const cursor = document.getElementById("strip-cursor");
    if (cursor && clip && clip.duration_s) {
      const xPos = (1000 * player.currentTime / clip.duration_s).toFixed(2);
      cursor.setAttribute("x1", xPos);
      cursor.setAttribute("x2", xPos);
      cursor.style.display = "";
    }

    const frame = frameAt(player.currentTime);
    if (!frame || !player.videoWidth) { return; }
    // The video is letterboxed inside its element when aspect ratios differ.
    const scale = Math.min(w / player.videoWidth, h / player.videoHeight);
    const vw = player.videoWidth * scale, vh = player.videoHeight * scale;
    const ox = (w - vw) / 2, oy = (h - vh) / 2;
    ctx.font = "12px system-ui, sans-serif";
    ctx.lineWidth = 2;
    for (const [cls, c, cx, cy, bw, bh] of frame[1]) {
      if (c < state.conf || bw * bh < state.min_area) { continue; }
      if (state.classes !== null && !state.classes.includes(cls)) { continue; }
      const color = seriesColor(allClasses.indexOf(cls));
      const x0 = ox + (cx - bw / 2) * vw, y0 = oy + (cy - bh / 2) * vh;
      ctx.strokeStyle = color;
      ctx.strokeRect(x0, y0, bw * vw, bh * vh);
      const label = cls + " " + c.toFixed(2);
      const tw = ctx.measureText(label).width + 8;
      const ly = y0 > 18 ? y0 - 18 : y0;
      ctx.fillStyle = "rgba(0,0,0,0.7)";
      ctx.fillRect(x0, ly, tw, 17);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, x0 + 4, ly + 13);
    }
  }

  function tick() {
    drawOverlay();
    if (player.requestVideoFrameCallback) { player.requestVideoFrameCallback(tick); }
  }
  if (player.requestVideoFrameCallback) {
    player.requestVideoFrameCallback(tick);
  } else {
    player.addEventListener("timeupdate", drawOverlay);
  }
  player.addEventListener("seeked", drawOverlay);
  player.addEventListener("loadedmetadata", drawOverlay);
  window.addEventListener("resize", drawOverlay);

  labels();
  load();
})();
