/* Head-to-head page for two video evals.
 *
 * A shell over one JSON endpoint (videos.services.video_compare.compare),
 * re-asked whenever the rule changes, exactly like the single-run alerts page:
 * the rule has one implementation, in Python. The rule lives in the query
 * string, so a view of the page is a link.
 */
(function () {
  "use strict";

  const root = document.getElementById("vec");
  if (!root) { return; }
  const $ = (id) => document.getElementById(id);

  function token(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }
  const colorA = token("--tgc-series-1", "#3987e5");
  const colorB = token("--tgc-series-2", "#e5813a");
  $("sw-a").style.background = colorA;
  $("sw-b").style.background = colorB;

  function esc(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }
  const pct = (x) => x == null ? "—" : (100 * x).toFixed(1) + "%";
  const secs = (x) => x == null ? "—" : x.toFixed(x < 10 ? 2 : 1) + " s";
  const clock = (s) => {
    if (s == null) { return "—"; }
    const m = Math.floor(s / 60), r = s - m * 60;
    return m + ":" + (r < 10 ? "0" : "") + r.toFixed(1);
  };

  // ------------------------------------------------------------- state
  const query = new URLSearchParams(location.search);
  const state = {
    conf_a: parseFloat(query.get("conf_a") || root.dataset.confA),
    conf_b: parseFloat(query.get("conf_b") || root.dataset.confB),
    k: parseInt(query.get("k") || "1", 10),
    n: parseInt(query.get("n") || "1", 10),
    gap: parseFloat(query.get("gap") || "0"),
    min_area: parseFloat(query.get("min_area") || "0"),
    classes: query.has("classes") ? query.get("classes").split(",").filter(Boolean) : null,
    gt: query.has("gt") ? query.get("gt") : (root.dataset.gtDefault || ""),
  };
  let data = null;
  let allClasses = [];

  function ruleParams() {
    const p = new URLSearchParams({
      a: root.dataset.a, b: root.dataset.b,
      conf_a: state.conf_a.toFixed(3), conf_b: state.conf_b.toFixed(3),
      k: state.k, n: state.n, gap: state.gap, min_area: state.min_area,
    });
    if (state.classes !== null) { p.set("classes", state.classes.join(",")); }
    if (state.gt) { p.set("gt", state.gt); }
    return p;
  }

  // ---------------------------------------------------------- controls
  const confA = $("r-conf-a"), confB = $("r-conf-b"), k = $("r-k"), n = $("r-n");
  const gap = $("r-gap"), area = $("r-area"), gtSelect = $("r-gt");
  confA.value = state.conf_a; confB.value = state.conf_b;
  k.value = state.k; n.value = state.n; gap.value = state.gap; area.value = state.min_area;
  gtSelect.value = state.gt;
  if (gtSelect.value !== state.gt) { state.gt = ""; }

  function labels() {
    $("v-conf-a").textContent = state.conf_a.toFixed(2);
    $("v-conf-b").textContent = state.conf_b.toFixed(2);
    $("v-gap").textContent = state.gap ? state.gap + " s" : "off";
    $("v-area").textContent = state.min_area ? (100 * state.min_area).toFixed(2) + "% of frame" : "any";
    const w = data && data.rules.a.window_s;
    $("v-window").textContent = state.k + " of " + state.n + (w != null ? " (" + w.toFixed(2) + " s)" : "");
  }

  let timer = null;
  function changed() {
    state.conf_a = parseFloat(confA.value);
    state.conf_b = parseFloat(confB.value);
    state.k = Math.max(1, parseInt(k.value || "1", 10));
    state.n = Math.max(1, parseInt(n.value || "1", 10));
    state.gap = parseFloat(gap.value);
    state.min_area = parseFloat(area.value);
    labels();
    clearTimeout(timer);
    timer = setTimeout(load, 200);
  }
  [confA, confB, gap, area].forEach((el) => el.addEventListener("input", changed));
  [k, n].forEach((el) => el.addEventListener("change", changed));
  gtSelect.addEventListener("change", () => { state.gt = gtSelect.value; changed(); });

  function renderClasses() {
    const box = $("classes");
    if (box.dataset.built === allClasses.join(",")) { return; }
    box.dataset.built = allClasses.join(",");
    box.innerHTML = allClasses.length ? "<span>Classes:</span>" : "";
    allClasses.forEach((cls) => {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "checkbox";
      input.dataset.cls = cls;
      input.checked = state.classes === null || state.classes.includes(cls);
      input.addEventListener("change", () => {
        const picked = [...box.querySelectorAll("input")].filter((i) => i.checked).map((i) => i.dataset.cls);
        state.classes = picked.length === allClasses.length ? null : picked;
        changed();
      });
      label.append(input, document.createTextNode(" " + cls));
      box.append(label);
    });
  }

  // -------------------------------------------------------------- load
  let inflight = null;
  async function load() {
    const params = ruleParams();
    history.replaceState(null, "", "?" + params.toString());
    if (inflight) { inflight.abort(); }
    inflight = new AbortController();
    let resp;
    try {
      resp = await fetch(root.dataset.dataUrl + "?" + params.toString(), { signal: inflight.signal });
    } catch (err) {
      if (err.name !== "AbortError") { $("rule-error").textContent = String(err); }
      return;
    }
    const body = await resp.json();
    if (!resp.ok) { $("rule-error").textContent = body.error || "Request failed."; return; }
    $("rule-error").textContent = "";
    data = body;
    if (data.classes.length > allClasses.length) { allClasses = data.classes; }
    labels();
    renderClasses();
    $("verdict").textContent = data.overview.verdict;
    renderOverview();
    renderSweep();
    renderRoc();
    renderIncidents();
    renderTracks();
    renderClips();
  }

  // ---------------------------------------------------------- overview
  const deltaClass = (better) => better === "b" ? "gain" : better === "a" ? "loss" : "flat";
  function renderOverview() {
    const rows = data.overview.rows.map((r) =>
      "<tr><td>" + esc(r.label) + '</td><td class="num">' + esc(r.a_text) + '</td><td class="num">' +
      esc(r.b_text) + '</td><td class="num ' + deltaClass(r.better) + '">' + esc(r.delta_text) + "</td></tr>");
    $("overview").innerHTML = '<thead><tr><th>Metric</th><th class="num">A</th><th class="num">B</th>' +
      '<th class="num">Δ (B − A)</th></tr></thead><tbody>' + rows.join("") + "</tbody>";
  }

  // ------------------------------------------------------------ charts
  const charts = {};
  function chart(id, wrapId, config, emptyText) {
    const wrap = $(wrapId);
    if (emptyText) {
      if (charts[id]) { charts[id].destroy(); delete charts[id]; }
      wrap.innerHTML = '<div class="tgc-status">' + esc(emptyText) + "</div>";
      return;
    }
    if (!wrap.querySelector("canvas")) { wrap.innerHTML = '<canvas id="' + id + '"></canvas>'; }
    if (typeof Chart === "undefined") { return; }
    if (charts[id]) {
      charts[id].data.datasets = config.data.datasets;
      charts[id].options.scales = config.options.scales;
      charts[id].update("none");
      return;
    }
    charts[id] = new Chart(wrap.querySelector("canvas"), config);
  }

  function axes(xTitle, yTitle, x) {
    const quiet = token("--body-quiet-color", "#999");
    const grid = token("--tgc-grid", "rgba(127,127,127,.15)");
    return {
      x: Object.assign({ type: "linear", title: { display: true, text: xTitle, color: quiet },
                         ticks: { color: quiet }, grid: { color: grid } }, x || {}),
      y: { beginAtZero: true, title: { display: true, text: yTitle, color: quiet },
           ticks: { color: quiet }, grid: { color: grid } },
    };
  }
  function line(label, points, color) {
    return { label, data: points, borderColor: color, backgroundColor: color, borderWidth: 2,
             pointRadius: 0, pointHoverRadius: 5, tension: 0 };
  }
  function marker(label, point, color) {
    return { label, data: point ? [point] : [], borderColor: token("--body-bg", "#fff"),
             backgroundColor: color, pointRadius: 7, pointHoverRadius: 8, borderWidth: 2,
             showLine: false };
  }
  const near = (list, conf) => list.find((p) => Math.abs(p.conf - conf) < 1e-6);
  const legend = { display: true, labels: { color: token("--body-fg", "#333"),
                   filter: (item) => item.text === "A" || item.text === "B" } };

  function renderSweep() {
    if (!data.negative_hours) {
      chart("sweep", "sweep-wrap", null, "No negative clips in these runs, so false alarms per hour " +
        "cannot be measured. Mark clips without the target objects as negative.");
      return;
    }
    const pts = (side) => data.sweep[side].map((p) => ({ x: p.conf, y: p.per_hour }));
    const curA = near(data.sweep.a, data.rules.a.conf), curB = near(data.sweep.b, data.rules.b.conf);
    chart("sweep", "sweep-wrap", {
      type: "line",
      data: { datasets: [
        line("A", pts("a"), colorA), line("B", pts("b"), colorB),
        marker("A now", curA && { x: curA.conf, y: curA.per_hour }, colorA),
        marker("B now", curB && { x: curB.conf, y: curB.per_hour }, colorB),
      ] },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "nearest", intersect: false },
        plugins: { legend, tooltip: { callbacks: {
          title: (items) => "confidence ≥ " + items[0].parsed.x.toFixed(2),
          label: (item) => item.dataset.label + ": " + item.parsed.y.toFixed(2) + " / hour" } } },
        scales: axes("confidence threshold", "false alarms per hour",
                     { min: Math.min(data.floor.a, data.floor.b), max: 1 }),
      },
    });
  }

  function renderRoc() {
    if (!data.operating) {
      chart("roc", "roc-wrap", null, "Pick a ground truth above to compare catch rates.");
      return;
    }
    const pts = (side) => data.operating[side].filter((p) => p.per_hour != null && p.event_recall != null)
      .map((p) => ({ x: p.per_hour, y: p.event_recall, conf: p.conf }));
    if (!pts("a").length && !pts("b").length) {
      chart("roc", "roc-wrap", null, "No labelled incidents or quiet footage to score against.");
      return;
    }
    const cur = (side) => {
      const p = near(data.operating[side], data.rules[side].conf);
      return p && p.per_hour != null ? { x: p.per_hour, y: p.event_recall, conf: p.conf } : null;
    };
    const scales = axes("false alarms per hour (all quiet footage)", "incidents caught");
    scales.y.max = 1;
    scales.y.ticks.callback = (v) => (100 * v).toFixed(0) + "%";
    chart("roc", "roc-wrap", {
      type: "line",
      data: { datasets: [
        line("A", pts("a"), colorA), line("B", pts("b"), colorB),
        marker("A now", cur("a"), colorA), marker("B now", cur("b"), colorB),
      ] },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "nearest", intersect: false },
        plugins: { legend, tooltip: { callbacks: {
          label: (item) => item.dataset.label + " at ≥ " + item.raw.conf.toFixed(2) + ": " +
            pct(item.parsed.y) + " caught, " + item.parsed.x.toFixed(2) + " false alarms / hour" } } },
        scales,
      },
    });
  }

  // ------------------------------------------------------------ tables
  function clipLink(side, videoId) {
    const p = new URLSearchParams({ clip: videoId, conf: state[side === "a" ? "conf_a" : "conf_b"].toFixed(3),
                                    k: state.k, n: state.n, gap: state.gap, min_area: state.min_area });
    if (state.classes !== null) { p.set("classes", state.classes.join(",")); }
    if (state.gt) { p.set("gt", state.gt); }
    return root.dataset[side === "a" ? "analyticsA" : "analyticsB"] + "?" + p.toString();
  }
  const OUTCOME = { only_b: "only B", only_a: "only A", both: "both", neither: "neither" };

  function renderIncidents() {
    const inc = data.incidents;
    $("inc-card").style.display = inc ? "" : "none";
    if (!inc) { return; }
    $("inc-tiles").innerHTML = [
      ["Caught by both", inc.both, ""], ["Only B caught", inc.only_b, "b"],
      ["Only A caught", inc.only_a, "a"], ["Missed by both", inc.neither, ""],
    ].map(([k, v, cls]) => '<div class="tile ' + cls + '"><div class="k">' + esc(k) +
      '</div><div class="v">' + v + "</div></div>").join("");
    $("inc-note").textContent = inc.total ? inc.chance_note : "No labelled incidents on these clips.";
    if (!inc.rows.length) { $("incidents").innerHTML = ""; return; }
    $("incidents").innerHTML = "<thead><tr><th>Clip</th><th>When</th><th>Classes</th><th>Outcome</th>" +
      '<th class="num">A detects after</th><th class="num">B detects after</th><th>Open</th></tr></thead><tbody>' +
      inc.rows.map((r) => "<tr><td>" + esc(r.clip) + "</td><td>" + clock(r.start) + "–" + clock(r.end) +
        "</td><td>" + esc(r.classes.join(", ")) + '</td><td><span class="pill ' + r.outcome + '">' +
        OUTCOME[r.outcome] + '</span></td><td class="num">' + (r.caught_a ? secs(r.latency_a) : "missed") +
        '</td><td class="num">' + (r.caught_b ? secs(r.latency_b) : "missed") + '</td><td><a href="' +
        clipLink("a", r.video_id) + '">A</a> · <a href="' + clipLink("b", r.video_id) + '">B</a></td></tr>').join("") +
      "</tbody>";
  }

  function renderTracks() {
    const rows = data.tracks;
    const show = rows && data.labelled_kind === "tracks";
    $("track-card").style.display = show ? "" : "none";
    if (!show) { return; }
    if (!rows.length) { $("tracks").innerHTML = '<tbody><tr><td class="empty">No labelled tracks.</td></tr></tbody>'; return; }
    $("tracks").innerHTML = "<thead><tr><th>Clip</th><th>Track</th><th>Appears</th>" +
      '<th class="num">A found</th><th class="num">B found</th><th class="num">Δ</th>' +
      '<th class="num">A first found after</th><th class="num">B first found after</th></tr></thead><tbody>' +
      rows.map((r) => "<tr><td>" + esc(r.clip) + "</td><td>#" + r.number + " " + esc(r.label) +
        "</td><td>" + clock(r.first_seen) + '</td><td class="num">' + pct(r.recall_a) + '</td><td class="num">' +
        pct(r.recall_b) + '</td><td class="num ' + (r.delta > 0 ? "gain" : r.delta < 0 ? "loss" : "flat") + '">' +
        (r.delta > 0 ? "+" : "") + (100 * r.delta).toFixed(1) + ' pp</td><td class="num">' + secs(r.ttd_a) +
        '</td><td class="num">' + secs(r.ttd_b) + "</td></tr>").join("") + "</tbody>";
  }

  function renderClips() {
    const signed = (a, b, lowerIsBetter) => {
      if (a == null || b == null) { return '<td class="num na">—</td>'; }
      const d = b - a;
      const cls = d === 0 ? "flat" : (d < 0) === lowerIsBetter ? "gain" : "loss";
      return '<td class="num ' + cls + '">' + (d > 0 ? "+" : "") + d + "</td>";
    };
    const n = (v) => v == null ? "—" : v;
    $("clips").innerHTML = "<thead><tr><th>Clip</th><th>Kind</th>" +
      '<th class="num">Alerts A</th><th class="num">Alerts B</th>' +
      '<th class="num">False alarms A</th><th class="num">B</th><th class="num">Δ</th>' +
      '<th class="num">Caught A</th><th class="num">B</th><th>Open</th></tr></thead><tbody>' +
      data.clip_rows.map((r) => "<tr><td>" + esc(r.name) + "</td><td>" +
        (r.negative ? "negative" : r.labelled ? "labelled" : "unlabelled") + '</td><td class="num">' +
        r.alerts_a + '</td><td class="num">' + r.alerts_b + '</td><td class="num">' + n(r.false_a) +
        '</td><td class="num">' + n(r.false_b) + "</td>" + signed(r.false_a, r.false_b, true) +
        '<td class="num">' + (r.incidents == null ? "—" : r.caught_a + " / " + r.incidents) +
        '</td><td class="num">' + (r.incidents == null ? "—" : r.caught_b + " / " + r.incidents) +
        '</td><td><a href="' + clipLink("a", r.video_id) + '">A</a> · <a href="' +
        clipLink("b", r.video_id) + '">B</a></td></tr>').join("") + "</tbody>";
  }

  labels();
  load();
})();
