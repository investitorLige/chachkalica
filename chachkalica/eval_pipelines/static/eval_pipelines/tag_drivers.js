/* "What drives errors" -- renders training.services.tag_drivers.report().
 *
 * Plain SVG and HTML, no chart library: every chart here is a handful of
 * marks (a band, a line, dots with whiskers, a forest of intervals, heatmap
 * cells), and drawing them by hand keeps the band/whisker semantics exact.
 *
 * Rules the builders keep, shared with tag_charts.js:
 *   - one y axis per chart, rates start at 0 -- a curve stretched to fill the
 *     plot makes a two-point wobble look like a cliff;
 *   - every interval drawn is a 95% one, and says so in its tooltip;
 *   - text in ink tokens, never in a series colour; colours come from CSS.
 */
(function () {
  "use strict";
  const root = document.getElementById("tgd");
  if (!root) { return; }
  const BASE = root.dataset.url;
  // Section 4's slices open in the tag-analytics gallery (tag_members.js).
  const members = window.TagMembers
    ? window.TagMembers.create({ dataUrl: root.dataset.membersUrl, imageUrl: root.dataset.imageUrl })
    : null;
  const $ = id => document.getElementById(id);
  const state = { population: "miss", cls: "", report: null, pairView: "model", pair: null, bands: null, seq: 0 };

  // ------------------------------------------------------------ format
  const esc = s => String(s === null || s === undefined ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  function pct(v) {
    if (v === null || v === undefined || !isFinite(v)) { return "—"; }
    if (v === 0) { return "0%"; }
    const p = v * 100;
    return (p >= 10 ? p.toFixed(0) : p >= 1 ? p.toFixed(1) : p.toFixed(2)) + "%";
  }

  /* A measure's value as the page writes it; mirrors tag_drivers.format_value. */
  function fmtX(meta, v) {
    if (v === null || v === undefined || !isFinite(v)) { return "—"; }
    if (meta.x_format === "px") { return Math.round(v) + " px"; }
    if (meta.x_format === "fraction" || (meta.log && v < 1.5)) { return pct(v); }
    let text = Math.abs(v) >= 20 ? v.toFixed(0) : v.toFixed(2).replace(/\.?0+$/, "");
    if (text === "-0") { text = "0"; }
    const unit = meta.unit || "";
    if (unit && unit.length <= 3) { text += (unit === "°" || unit === "%") ? unit : " " + unit; }
    return text;
  }

  const fmtP = p => (p === null || p === undefined) ? "—"
    : p < 0.001 ? "p < 0.001" : "p = " + p.toFixed(3);
  // A p-value in words: how often chance alone would draw a pattern this strong.
  const chanceText = p => p < 0.001 ? "less than 1 in 1,000"
    : p >= 0.1 ? `about ${Math.round(p * 10)} in 10` : `about 1 in ${Math.round(1 / p).toLocaleString()}`;

  function niceRate(m) {
    const steps = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1];
    for (const s of steps) { if (s >= m * 1.04) { return s; } }
    return 1;
  }

  function rateTicks(max) {
    const step = max <= 0.05 ? 0.01 : max <= 0.1 ? 0.025 : max <= 0.25 ? 0.05 : max <= 0.5 ? 0.1 : 0.2;
    const out = [];
    for (let v = 0; v <= max + 1e-9; v += step) { out.push(+v.toFixed(4)); }
    return out;
  }

  function scale(d0, d1, r0, r1, log) {
    if (log) {
      const a = Math.log10(d0), b = Math.log10(d1);
      return v => r0 + (Math.log10(Math.max(v, 1e-12)) - a) / ((b - a) || 1) * (r1 - r0);
    }
    return v => r0 + (v - d0) / ((d1 - d0) || 1) * (r1 - r0);
  }

  function xTicks(d0, d1, log, discreteValues) {
    if (discreteValues && discreteValues.length <= 12) { return discreteValues; }
    if (log) {
      const out = [];
      for (let e = Math.floor(Math.log10(d0)); e <= Math.ceil(Math.log10(d1)); e++) {
        [1, 2, 5].forEach(m => { const v = m * Math.pow(10, e); if (v >= d0 && v <= d1) { out.push(v); } });
      }
      if (out.length >= 2) { return out.length > 7 ? out.filter((_, i) => i % 2 === 0) : out; }
      return [d0, Math.sqrt(d0 * d1), d1];
    }
    const span = d1 - d0 || 1;
    const raw = span / 5;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw) || raw;
    const out = [];
    for (let v = Math.ceil(d0 / step) * step; v <= d1 + 1e-9; v += step) { out.push(+v.toFixed(10)); }
    return out;
  }

  const path = pts => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");

  // ------------------------------------------------------------ tooltip
  const tip = $("tgd-tip");
  function place(ev) {
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + w > window.innerWidth - 8) { x = ev.clientX - w - pad; }
    if (y + h > window.innerHeight - 8) { y = ev.clientY - h - pad; }
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  }
  root.addEventListener("mouseover", ev => {
    const el = ev.target.closest("[data-tip]");
    if (!el) { tip.hidden = true; return; }
    tip.innerHTML = el.getAttribute("data-tip");
    tip.hidden = false;
    place(ev);
  });
  root.addEventListener("mousemove", ev => { if (!tip.hidden) { place(ev); } });
  root.addEventListener("mouseleave", () => { tip.hidden = true; });

  // ------------------------------------------------------------ shared rate chart
  /* One measure against a rate: an optional band + line (a fit), dots with
     whiskers (grouped observations), an optional histogram strip, and the
     overall average as a dashed reference. */
  function rateChart(spec) {
    const W = 440, L = 42, R = 12, T = 10, PH = 150, HG = 6, HH = spec.histogram ? 30 : 0, XL = 16;
    const H = T + PH + (HH ? HG + HH : 0) + XL + 6;
    const meta = spec.meta;
    const xs = [];
    (spec.points || []).forEach(p => { xs.push(p.lo !== undefined ? p.lo : p.x, p.hi !== undefined ? p.hi : p.x); });
    if (spec.line) { xs.push(...spec.line.x); }
    let d0 = Math.min(...xs.filter(v => v !== null && (!meta.log || v > 0)));
    let d1 = Math.max(...xs.filter(v => v !== null));
    if (spec.discrete) {
      const step = spec.points.length > 1 ? (d1 - d0) / (spec.points.length - 1) : 1;
      d0 -= step / 2; d1 += step / 2;
    } else if (d1 <= d0) { d0 -= 0.5; d1 += 0.5; }
    if (meta.log && !(d0 > 0)) { d0 = d1 / 100; }
    const x = scale(d0, d1, L, W - R, meta.log);

    let top = spec.baseline || 0;
    (spec.points || []).forEach(p => { top = Math.max(top, p.high !== null && p.high !== undefined ? p.high : p.rate || 0); });
    if (spec.line) { top = Math.max(top, ...(spec.line.high || spec.line.rate).filter(v => v !== null)); }
    if (spec.line2) { top = Math.max(top, ...spec.line2.rate.filter(v => v !== null)); }
    const ymax = niceRate(top);
    const y = scale(0, ymax, T + PH, T, false);

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(spec.aria || "")}">`;
    rateTicks(ymax).forEach(v => {
      s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>`;
      s += `<text x="${L - 6}" y="${y(v) + 3.5}" text-anchor="end">${pct(v)}</text>`;
    });
    const axisY = T + PH + (HH ? HG + HH : 0);
    const ticks = xTicks(d0, d1, meta.log, spec.discrete ? spec.points.map(p => p.x) : null);
    ticks.forEach(v => {
      s += `<text x="${x(v)}" y="${axisY + 13}" text-anchor="middle">${esc(fmtX(meta, v))}</text>`;
    });
    s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${T + PH}" y2="${T + PH}"/>`;

    if (spec.histogram && spec.histogram.counts && spec.histogram.counts.length) {
      const hTop = T + PH + HG, hist = spec.histogram;
      const maxC = Math.max(...hist.counts) || 1;
      hist.counts.forEach((c, i) => {
        const a = hist.edges[i], b = hist.edges[i + 1];
        if (a === undefined || b === undefined || (meta.log && a <= 0)) { return; }
        const x0 = Math.max(L, x(a)), x1 = Math.min(W - R, x(b));
        const h = c / maxC * HH;
        if (x1 - x0 > 0.3 && h > 0) {
          s += `<rect class="hist" x="${x0 + 0.5}" y="${hTop + HH - h}" width="${Math.max(0.6, x1 - x0 - 1)}" height="${h}" rx="1"`
            + ` data-tip="${esc(`<b>${c}</b> rows between ${fmtX(meta, a)} and ${fmtX(meta, b)}`)}"/>`;
        }
      });
    }

    if (spec.baseline !== null && spec.baseline !== undefined) {
      s += `<line class="base" x1="${L}" x2="${W - R}" y1="${y(spec.baseline)}" y2="${y(spec.baseline)}"/>`;
      s += `<text x="${W - R}" y="${y(spec.baseline) - 4}" text-anchor="end">average ${pct(spec.baseline)}</text>`;
    }

    if (spec.line) {
      const ln = spec.line, pts = [], up = [], dn = [];
      ln.x.forEach((v, i) => {
        if (v === null || ln.rate[i] === null || (meta.log && v <= 0)) { return; }
        pts.push([x(v), y(ln.rate[i])]);
        if (ln.low) { dn.push([x(v), y(ln.low[i])]); up.push([x(v), y(ln.high[i])]); }
      });
      if (up.length) { s += `<path class="band" d="${path(up.concat(dn.reverse()))}Z"/>`; }
      if (pts.length) { s += `<path class="line" d="${path(pts)}"/>`; }
    }
    // A second, dashed line to compare against (section 2's straight model).
    if (spec.line2) {
      const pts = [];
      spec.line2.x.forEach((v, i) => {
        if (v === null || spec.line2.rate[i] === null || (meta.log && v <= 0)) { return; }
        pts.push([x(v), y(spec.line2.rate[i])]);
      });
      if (pts.length) { s += `<path class="line2" d="${path(pts)}"/>`; }
    }

    (spec.points || []).forEach(p => {
      if (p.x === null || p.rate === null || (meta.log && p.x <= 0)) { return; }
      const cx = x(p.x), cls = spec.pointClass || "dot";
      if (p.low !== null && p.low !== undefined) {
        s += `<line class="whisk ${cls === "raw" ? "raw" : ""}" x1="${cx}" x2="${cx}" y1="${y(p.low)}" y2="${y(p.high)}"/>`;
      }
      const lo = p.lo !== undefined ? p.lo : p.x, hi = p.hi !== undefined ? p.hi : p.x;
      const range = lo === hi ? fmtX(meta, p.x) : `${fmtX(meta, lo)} – ${fmtX(meta, hi)}`;
      const tipText = `<b>${esc(spec.label)}</b> ${esc(range)}<br>${esc(spec.noun)} <b>${pct(p.rate)}</b>`
        + (p.low !== null && p.low !== undefined ? ` <span class="q">(95%: ${pct(p.low)}–${pct(p.high)})</span>` : "")
        + `<br><span class="q">${p.n} rows</span>`;
      const hx0 = spec.discrete ? cx - 12 : Math.max(L, x(lo)) - 2, hx1 = spec.discrete ? cx + 12 : Math.min(W - R, x(hi)) + 2;
      s += `<rect class="hit" x="${hx0}" y="${T}" width="${Math.max(16, hx1 - hx0)}" height="${PH}" data-tip="${esc(tipText)}"/>`;
      s += `<circle class="${cls}" cx="${cx}" cy="${y(p.rate)}" r="4"/>`;
    });
    return s + "</svg>";
  }

  const noun = () => state.population === "miss" ? "missed" : "false alarms";
  const rateNoun = () => state.population === "miss" ? "miss rate" : "false-alarm rate";

  // ------------------------------------------------------------ 0. summary
  function renderSummary(r) {
    $("tgd-tiles").innerHTML = [
      ["Rows", r.rows.toLocaleString() + (r.rows_total > r.rows ? ` <span class="tgd-badge">sample of ${r.rows_total.toLocaleString()}</span>` : "")],
      [state.population === "miss" ? "Missed" : "False alarms", r.events.toLocaleString()],
      [rateNoun()[0].toUpperCase() + rateNoun().slice(1), pct(r.baseline)],
      ["Scored at", `conf ≥ ${r.score_cut} · IoU ${r.iou}`],
    ].map(([k, v]) => `<div class="tgd-tile"><div class="k">${esc(k)}</div><div class="v">${v}</div></div>`).join("");
    const icon = { effect: "", rule: "▲", model: "◎", none: "–" };
    $("tgd-summary").innerHTML = (r.summary || []).map(line => {
      const ico = line.kind === "effect" ? (line.direction === "up" ? "▲" : "▼") : icon[line.kind] || "";
      return `<li><span class="ico">${ico}</span>${line.html}</li>`;
    }).join("") || `<li>Nothing stands out.</li>`;
    $("tgd-summary-section").hidden = false;
  }

  // ------------------------------------------------------------ 1. trends
  // The verdict badge and p chip a curve card carries in its header.
  function curveHead(label, sm) {
    const verdict = sm ? sm.verdict : "none";
    const badge = verdict === "clear" ? `Clear trend · ${sm.shape}` : verdict === "weak" ? `Weak trend · ${sm.shape}` : "No clear trend";
    const chip = sm && sm.p_value !== null && sm.p_value !== undefined ? `<span class="tgd-p ${verdict}" data-tip="${esc(
      `If ${label} had no effect, chance alone would draw a pattern this strong <b>${chanceText(sm.p_value)}</b> times.`
      + `<br><span class="q">Smaller = more sure it is real. It says nothing about how big the effect is.</span>`)}">${fmtP(sm.p_value)}</span>` : "";
    return `<div class="head"><h4>${esc(label)}</h4><span class="tgd-badges">${chip}
      <span class="tgd-badge ${verdict}">${esc(badge)}</span></span></div>`;
  }

  // ------------------------------------------------------------ 2b. curves
  function renderGam(r) {
    const c = r.curves, box = $("tgd-gam");
    if (!c || !c.available) {
      box.innerHTML = `<div class="tgd-empty">${esc(c ? c.why : "No curves.")}</div>`;
      return;
    }
    box.innerHTML = c.curves.map(k => {
      const meta = { x_format: k.x_format, log: k.log, unit: k.unit };
      let cap;
      if (k.verdict === "none") {
        cap = `With the others held fixed, a flat line fits inside the band (${fmtP(k.p_value)}): no effect of its own that this data can show.`;
      } else if (k.shape === "rising" || k.shape === "falling") {
        cap = `Others held fixed, ${rateNoun()} goes from <b>${pct(k.start)}</b> at ${esc(fmtX(k, k.from_x))} to <b>${pct(k.end)}</b> at ${esc(fmtX(k, k.to_x))} (${fmtP(k.p_value)}).`;
      } else {
        cap = `Others held fixed, ${esc(k.shape)}: from ${pct(k.start)} through ${pct(k.shape.startsWith("peaks") ? k.max : k.min)} to ${pct(k.end)} across the middle 90% of rows (${fmtP(k.p_value)}).`;
      }
      const bend = k.p_curved === null
        ? "Too few distinct values to bend, so it is drawn straight."
        : k.p_curved < 0.05
          ? `<b>It bends:</b> the dashed straight line misses its shape (${fmtP(k.p_curved)}), so trust this over its section 2 row.`
          : `A straight line is enough here (${fmtP(k.p_curved)}): its section 2 row tells the same story.`;
      const chart = rateChart({
        meta, label: k.label, noun: noun() + " (raw)", baseline: c.baseline,
        points: k.bins, pointClass: "raw", discrete: k.discrete,
        line: { x: k.x, rate: k.rate, low: k.low, high: k.high },
        line2: { x: k.x, rate: k.straight },
        aria: `${k.label} against ${rateNoun()}, others held fixed`,
      });
      return `<div class="tgd-card">${curveHead(k.label, k)}
        <div class="tgd-legend"><span><i class="line"></i>curve, others fixed (95% band)</span><span><i class="line2"></i>straight line (section 2)</span><span><i class="raw"></i>raw rate</span></div>
        ${chart}
        <p class="cap">${cap}</p>
        <p class="cap">${bend}</p>
        <p class="cap">${k.coverage < 0.999 ? `measured on ${pct(k.coverage)} of rows · ` : ""}${k.scope === "frame" ? "frame-wide" : "per box"}${k.log ? " · log axis" : ""}</p>
      </div>`;
    }).join("");
    $("tgd-gam-note").innerHTML = c.by_frame
      ? `Bands and p-values count <b>${c.frames.toLocaleString()} frames</b>, not ${c.rows.toLocaleString()} boxes: boxes of one frame fail together.`
      : "";
  }

  function renderTrends(r) {
    const box = $("tgd-trends");
    if (!r.trends.length) {
      box.innerHTML = `<div class="tgd-empty">No numeric measure on this population. Measure the dataset's images
        or boxes from the tag analytics page to get some.</div>`;
    } else {
      box.innerHTML = r.trends.map(t => {
        const sm = t.smooth || t.test;
        const verdict = sm ? sm.verdict : "none";
        const badge = verdict === "clear" ? `Clear trend · ${sm.shape}` : verdict === "weak" ? `Weak trend · ${sm.shape}` : "No clear trend";
        let cap;
        if (!sm) {
          cap = "Too few rows or distinct values to fit a trend; the dots are all there is.";
        } else if (!t.smooth) {
          cap = verdict === "none"
            ? `With only ${t.bins.length} distinct values there is no curve to fit; the groups' difference could be chance (${fmtP(sm.p_value)}).`
            : `With only ${t.bins.length} distinct values there is no curve to fit, but the groups really differ: ${pct(sm.start)} at ${esc(fmtX(t, sm.from_x))} vs <b>${pct(sm.end)}</b> at ${esc(fmtX(t, sm.to_x))} (${fmtP(sm.p_value)}).`;
        } else if (verdict === "none") {
          cap = `A flat line fits inside the band (${fmtP(sm.p_value)}): what wiggles here is noise.`;
        } else if (sm.shape === "rising" || sm.shape === "falling") {
          cap = `${rateNoun()[0].toUpperCase() + rateNoun().slice(1)} goes from <b>${pct(sm.start)}</b> at ${esc(fmtX(t, sm.from_x))} to <b>${pct(sm.end)}</b> at ${esc(fmtX(t, sm.to_x))} (${fmtP(sm.p_value)}).`;
        } else {
          cap = `${esc(sm.shape[0].toUpperCase() + sm.shape.slice(1))}: from ${pct(sm.start)} through ${pct(sm.shape.startsWith("peaks") ? sm.max : sm.min)} to ${pct(sm.end)} across the middle 90% of rows (${fmtP(sm.p_value)}).`;
        }
        const meta = { x_format: t.x_format, log: t.log, unit: t.unit };
        const chart = rateChart({
          meta, label: t.label, noun: noun(), baseline: t.baseline, histogram: t.histogram,
          points: t.bins, discrete: t.mode === "discrete",
          line: t.smooth ? { x: t.smooth.x, rate: t.smooth.rate, low: t.smooth.low, high: t.smooth.high } : null,
          aria: `${t.label} against ${rateNoun()}`,
        });
        return `<div class="tgd-card">
          <div class="head"><h4>${esc(t.label)}</h4><span class="tgd-badges">
            ${sm && sm.p_value !== null ? `<span class="tgd-p ${verdict}" data-tip="${esc(
              `If ${t.label} had no effect, chance alone would draw a pattern this strong <b>${chanceText(sm.p_value)}</b> times.`
              + `<br><span class="q">Smaller = more sure it is real. It says nothing about how big the effect is.</span>`)}">${fmtP(sm.p_value)}</span>` : ""}
            <span class="tgd-badge ${verdict}">${esc(badge)}</span></span></div>
          ${chart}
          <p class="cap">${cap}</p>
          <p class="cap">${t.n.toLocaleString()} rows measured${t.coverage < 0.999 ? ` (${pct(t.coverage)} of all)` : ""}
            · ${t.scope === "frame" ? "frame-wide" : "per box"}${t.log ? " · log axis" : ""}
            ${t.rho !== null ? ` · <span class="tgd-rho" data-tip="${esc(
              "Rank correlation, from −1 to +1: + means higher values come with more errors, − with fewer, "
              + "0 no steady direction. A curve that rises then falls (or the reverse) also lands near 0. "
              + "This is not the p-value.")}">rank correlation (direction) = ${t.rho.toFixed(2)}</span>` : ""}</p>
        </div>`;
      }).join("");
    }
    $("tgd-trends-section").hidden = false;
  }

  // ------------------------------------------------------------ 2. regression
  function renderForest(r) {
    const reg = r.regression, box = $("tgd-forest");
    $("tgd-regression-section").hidden = false;
    if (!reg.available) { box.innerHTML = `<div class="tgd-empty">${esc(reg.why)}</div>`; return; }
    const all = [];
    reg.effects.forEach(e => { all.push(e.low, e.high, e.alone.low, e.alone.high); });
    const vals = all.filter(v => v !== null && v > 0);
    // Padded a little so a whisker never ends exactly on the plot's edge.
    const lo = Math.max(1 / 40, Math.min(0.5, ...vals) / 1.25), hi = Math.min(40, Math.max(2, ...vals) * 1.25);
    const W = 440, P = 10, x = scale(lo, hi, P, W - P, true);
    const ticks = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16].filter(v => v >= lo && v <= hi);
    const tickLabel = v => v >= 1 ? "×" + v : "×1/" + Math.round(1 / v);

    let head = `<svg viewBox="0 0 ${W} 30">`;
    ticks.forEach(v => { head += `<text x="${x(v)}" y="12" text-anchor="middle">${tickLabel(v)}</text>`; });
    head += `<text x="${x(1) - 6}" y="26" text-anchor="end">← fewer errors</text>`;
    head += `<text x="${x(1) + 6}" y="26">more errors →</text></svg>`;

    let rows = "";
    reg.effects.forEach(e => {
      const name = e.missing ? `${e.label} ${e.missing_label}` : e.level !== null ? `${e.label} = ${e.level}` : e.label;
      const contrast = e.missing ? "vs the rest" : e.level !== null ? `vs ${e.from}` : `${e.from} → ${e.to}`;
      const unsure = e.low !== null && e.high !== null && e.low <= 1 && e.high >= 1;
      const clampX = v => x(Math.min(hi, Math.max(lo, v)));
      let svg = `<svg viewBox="0 0 ${W} 22">`;
      ticks.forEach(v => { svg += `<line class="${v === 1 ? "one" : "grid"}" x1="${x(v)}" x2="${x(v)}" y1="0" y2="22"/>`; });
      if (e.alone.odds_ratio !== null) {
        svg += `<circle class="ring" cx="${clampX(e.alone.odds_ratio)}" cy="11" r="4.5"/>`;
      }
      svg += `<line class="ci" x1="${clampX(e.low)}" x2="${clampX(e.high)}" y1="11" y2="11"/>`;
      svg += `<circle class="est" cx="${clampX(e.odds_ratio)}" cy="11" r="5.5"/></svg>`;
      const tipText = `<b>${esc(name)}</b> <span class="q">(${esc(contrast)})</span><br>`
        + `Odds of an error ×<b>${e.odds_ratio.toFixed(2)}</b> <span class="q">(95%: ${e.low.toFixed(2)}–${e.high.toFixed(2)}, ${fmtP(e.p_value)})</span><br>`
        + `${rateNoun()}: ${pct(e.rate_from)} → <b>${pct(e.rate_to)}</b>, others held fixed<br>`
        + `<span class="q">Alone: ×${(e.alone.odds_ratio || 0).toFixed(2)}, ${pct(e.alone.rate_from)} → ${pct(e.alone.rate_to)}</span>`
        + (unsure ? `<br><span class="q">The interval crosses ×1: can't tell this from no effect.</span>` : "");
      const warn = e.confounded
        ? `<span class="warn" data-tip="${esc("Alone this looks like ×" + (e.alone.odds_ratio || 0).toFixed(2) + "; with the other measures held fixed it is ×" + e.odds_ratio.toFixed(2) + ". Another measure travels with this one, so its single-measure chart is misleading.")}">⚠ looks different alone</span>` : "";
      const fade = unsure ? " faded" : "";
      // (1) marks the "from" state and (2) the "to" state, on the label and on the rates alike.
      const mk = n => `<span class="mk">${n}</span>`;
      const nameHtml = e.level !== null || e.missing ? `${esc(name)} ${mk(2)}` : esc(name);
      const contrastHtml = e.missing ? `vs the rest ${mk(1)}` : e.level !== null ? `vs ${esc(e.from)} ${mk(1)}`
        : `${esc(e.from)} ${mk(1)} → ${esc(e.to)} ${mk(2)}`;
      rows += `<div class="lab${fade}" data-tip="${esc(tipText)}"><span class="nm">${nameHtml}</span><span class="ct">${contrastHtml}</span>${warn}</div>`;
      rows += `<div class="plot${fade}" data-tip="${esc(tipText)}">${svg}</div>`;
      rows += `<div class="eff${fade}"><span>${pct(e.rate_from)} ${mk(1)} <span class="arrow">→</span> <b>${pct(e.rate_to)}</b> ${mk(2)}</span>`
        + `<span class="alone">alone: ${pct(e.alone.rate_from)} ${mk(1)} → ${pct(e.alone.rate_to)} ${mk(2)}</span></div>`;
    });
    box.innerHTML = `<div class="tgd-legend">
        <span><i class="est"></i>effect with every other measure held fixed</span>
        <span><i class="ring"></i>same measure looked at alone</span>
        <span>faded = interval crosses ×1, i.e. not distinguishable from no effect</span>
      </div>
      <div class="tgd-forest">
        <div class="hd">Measure (what changes)</div><div class="hd">${head}</div><div class="hd">${esc(rateNoun())}, others fixed</div>
        ${rows}
      </div>
      <p class="cap">${reg.rows.toLocaleString()} rows · in-sample AUC ${reg.auc_in_sample !== null ? reg.auc_in_sample.toFixed(2) : "—"}
        · deviance explained (pseudo-R²) ${pct(reg.pseudo_r2)}. A low pseudo-R² is normal here: it says a lot of what goes
        wrong is not in these columns, not that the effects above are unreal.</p>`;
  }

  // ------------------------------------------------------------ 3. model
  function renderModel(r) {
    const m = r.model;
    $("tgd-model-section").hidden = false;
    if (!m.available) {
      $("tgd-model-fit").innerHTML = `<div class="tgd-empty">${esc(m.why)}</div>`;
      $("tgd-importance").innerHTML = "";
      $("tgd-pd").innerHTML = "";
      $("tgd-pair").hidden = true;
      return;
    }
    const auc = m.auc;
    const reading = auc === null ? "" : auc < 0.6 ? "barely better than a coin flip: these measures say little about what goes wrong."
      : auc < 0.7 ? "some signal: they explain part of what goes wrong, and a lot is elsewhere (labels, appearance, things nobody measured)."
        : auc < 0.8 ? "a real signal: they explain a good part of what goes wrong."
          : "a strong signal: they explain much of what goes wrong.";
    $("tgd-model-fit").innerHTML = `<h4>How much can these measures explain?</h4>
      <div class="tgd-tiles" style="margin-top:8px">
        <div class="tgd-tile"><div class="k">AUC on unseen rows</div><div class="v">${auc !== null ? auc.toFixed(2) : "—"}</div></div>
        <div class="tgd-tile"><div class="k">Trained / checked on</div><div class="v">${m.train.toLocaleString()} / ${m.holdout.toLocaleString()}</div></div>
        <div class="tgd-tile"><div class="k">Trees</div><div class="v">${m.rounds}</div></div>
      </div>
      <p class="cap"><b>${auc !== null ? auc.toFixed(2) : "—"}</b>: ${esc(reading)}</p>
      <p class="cap">AUC is the chance that, of one row that went wrong and one that didn't, the model rates the wrong one as riskier.
        Log-loss on the unseen rows went ${m.baseline_loss} → ${m.holdout_loss} (lower is better; the first number is guessing the average).</p>`;

    const maxDrop = Math.max(0.001, ...m.importance.map(i => (i.drop || 0) + (i.spread || 0)));
    $("tgd-importance").innerHTML = `<h4>Importance: what the model leans on</h4>
      <p class="cap">How far the AUC drops when that column is scrambled. Near zero = the model gets nothing from it.</p>
      <div class="tgd-bars">${m.importance.map(i => {
        const d = Math.max(0, i.drop || 0), sp = i.spread || 0;
        const tipText = `<b>${esc(i.label)}</b>: AUC drops by ${(i.drop || 0).toFixed(3)} when scrambled <span class="q">(± ${sp.toFixed(3)} over 3 shuffles)</span>`;
        return `<span data-tip="${esc(tipText)}">${esc(i.label)}</span>
          <div class="track" data-tip="${esc(tipText)}"><div class="fill" style="width:${d / maxDrop * 100}%"></div>
            <div class="spread" style="left:${Math.max(0, d - sp) / maxDrop * 100}%;width:${(Math.min(maxDrop, d + sp) - Math.max(0, d - sp)) / maxDrop * 100}%"></div></div>
          <span class="v">${(i.drop || 0) > 0.0005 ? "−" + i.drop.toFixed(3) : (i.drop || 0) < -0.0005 ? "+" + (-i.drop).toFixed(3) : "0"}</span>`;
      }).join("")}</div>`;

    renderPd(m);

    // Pair pickers
    const opts = m.numeric.map(n => `<option value="${esc(n.key)}">${esc(n.label)}</option>`).join("");
    const px = $("tgd-pair-x"), py = $("tgd-pair-y");
    px.innerHTML = opts; py.innerHTML = opts;
    $("tgd-pair").hidden = m.numeric.length < 2;
    if (r.pair) {
      px.value = r.pair.x.key; py.value = r.pair.y.key;
      state.pair = r.pair;
      renderPair();
    }
  }

  // Effect curves; drawn once without bands, again when the bootstrap lands.
  function renderPd(m) {
    const bands = state.bands && state.bands.available ? state.bands.curves : {};
    const bandLabel = state.bands && state.bands.available ? "model, others held fixed (95% band)" : "model, others held fixed";
    $("tgd-pd").innerHTML = m.curves.map(c => {
      const band = bands[c.feature];
      if (c.kind === "numeric") {
        const meta = { x_format: c.x_format, log: c.log, unit: c.unit };
        const chart = rateChart({
          meta, label: c.label, noun: noun() + " (raw)", baseline: m.baseline,
          points: c.observed, pointClass: "raw",
          line: band ? { x: c.x, rate: c.rate, low: band.low, high: band.high } : { x: c.x, rate: c.rate },
          aria: `model effect of ${c.label}`,
        });
        return `<div class="tgd-card"><div class="head"><h4>${esc(c.label)}</h4></div>
          <div class="tgd-legend"><span><i class="line"></i>${bandLabel}</span><span><i class="raw"></i>raw rate (95% whiskers)</span><span><i class="dash"></i>average</span></div>
          ${chart}</div>`;
      }
      const top = Math.max(m.baseline || 0, ...c.bars.map((b, i) => Math.max(b.rate || 0, b.observed || 0, band ? band.high[i] || 0 : 0)));
      const ymax = niceRate(top);
      return `<div class="tgd-card"><div class="head"><h4>${esc(c.label)}</h4></div>
        <div class="tgd-legend"><span><i class="line"></i>${bandLabel}</span><span><i class="raw"></i>raw rate</span></div>
        <div class="tgd-bars">${c.bars.map((b, i) => {
          const lo = band ? band.low[i] : null, hi = band ? band.high[i] : null;
          const tipText = `<b>${esc(c.label)} = ${esc(b.level)}</b><br>model, others fixed: <b>${pct(b.rate)}</b>`
            + (lo !== null ? ` <span class="q">(95%: ${pct(lo)}–${pct(hi)})</span>` : "")
            + `<br>raw: ${pct(b.observed)} <span class="q">over ${b.n} rows</span>`;
          return `<span data-tip="${esc(tipText)}">${esc(b.level)}</span>
            <div class="track" data-tip="${esc(tipText)}"><div class="fill" style="width:${(b.rate || 0) / ymax * 100}%"></div>
              ${lo !== null ? `<div class="spread" style="left:${lo / ymax * 100}%;width:${Math.max(0, hi - lo) / ymax * 100}%"></div>` : ""}
              ${b.observed !== null ? `<div class="obs" style="left:${b.observed / ymax * 100}%"></div>` : ""}</div>
            <span class="v">${pct(b.rate)}</span>`;
        }).join("")}</div>
        <p class="cap">Bars run 0 to ${pct(ymax)}. Average ${pct(m.baseline)}.${band ? " The dark line inside each bar is its 95% range." : ""}</p></div>`;
    }).join("");
  }

  function loadBands(r) {
    const seq = state.seq, note = $("tgd-pd-note");
    state.bands = null;
    if (!r.model.available) { note.textContent = ""; return; }
    note.textContent = "· computing uncertainty bands…";
    fetch(url({ mode: "bands" }), { credentials: "same-origin" })
      .then(res => res.json())
      .then(b => {
        if (seq !== state.seq) { return; }
        if (b.error || !b.available) {
          note.textContent = b.why ? `· no bands: ${b.why}` : "";
          return;
        }
        state.bands = b;
        note.innerHTML = `· bands from ${b.reps} refits on resampled ${b.by_frame ? `frames (${b.frames.toLocaleString()})` : "rows"}`;
        renderPd(r.model);
      })
      .catch(() => { if (seq === state.seq) { note.textContent = ""; } });
  }

  function heatColor(v, max) {
    if (v === null || v === undefined) { return "transparent"; }
    const a = 0.06 + 0.84 * Math.min(1, v / (max || 1));
    return `rgba(var(--tgd-rate), ${a.toFixed(3)})`;
  }

  function renderPair() {
    const p = state.pair, body = $("tgd-pair-body");
    if (!p) { body.innerHTML = ""; return; }
    const xMeta = p.x, yMeta = p.y;
    let html;
    if (state.pairView === "model") {
      const max = Math.max(...p.model.flat().filter(v => v !== null), p.baseline || 0);
      html = `<div class="tgd-heat-wrap"><table class="tgd-heat"><thead><tr><th class="axisname">${esc(yMeta.label)} ↓ · ${esc(xMeta.label)} →</th>`
        + p.x.values.map(v => `<th>${esc(fmtX(xMeta, v))}</th>`).join("") + `</tr></thead><tbody>`;
      p.model.forEach((row, j) => {
        html += `<tr><th>${esc(fmtX(yMeta, p.y.values[j]))}</th>` + row.map((v, i) => {
          const t = `<b>${esc(xMeta.label)}</b> ${esc(fmtX(xMeta, p.x.values[i]))}, <b>${esc(yMeta.label)}</b> ${esc(fmtX(yMeta, p.y.values[j]))}<br>model ${esc(rateNoun())}: <b>${pct(v)}</b> <span class="q">(others held fixed)</span>`;
          return `<td style="background:${heatColor(v, max)}" data-tip="${esc(t)}">${pct(v)}</td>`;
        }).join("") + `</tr>`;
      });
      html += `</tbody></table></div>` + scaleLegend(max)
        + `<p class="cap">The model's ${esc(rateNoun())} with these two measures set to each cell's values and every other column left as it really is.
          An <b>interaction</b> shows as one corner much darker than you'd expect from its row and column.</p>`;
    } else {
      const ob = p.observed;
      if (!ob.cells.length) {
        html = `<div class="tgd-empty">Too few rows are measured on both to split into cells.</div>`;
      } else {
        const max = Math.max(...ob.cells.flat().map(c => c.rate).filter(v => v !== null), p.baseline || 0);
        html = `<div class="tgd-heat-wrap"><table class="tgd-heat"><thead><tr><th class="axisname">${esc(yMeta.label)} ↓ · ${esc(xMeta.label)} →</th>`
          + ob.x_labels.map(l => `<th>${esc(l)}</th>`).join("") + `</tr></thead><tbody>`;
        ob.cells.forEach((row, j) => {
          html += `<tr><th>${esc(ob.y_labels[j])}</th>` + row.map((c, i) => {
            const thin = c.n < 30;
            const t = `<b>${esc(xMeta.label)}</b> ${esc(ob.x_labels[i])}, <b>${esc(yMeta.label)}</b> ${esc(ob.y_labels[j])}<br>raw ${esc(rateNoun())}: <b>${pct(c.rate)}</b>`
              + (c.low !== null ? ` <span class="q">(95%: ${pct(c.low)}–${pct(c.high)})</span>` : "") + `<br><span class="q">${c.n} rows${thin ? " — too few to trust" : ""}</span>`;
            return `<td class="${thin ? "thin" : ""}" style="background:${heatColor(c.rate, max)}" data-tip="${esc(t)}">${c.n ? pct(c.rate) : "·"}</td>`;
          }).join("") + `</tr>`;
        });
        html += `</tbody></table></div>` + scaleLegend(max)
          + `<p class="cap">Raw ${esc(rateNoun())} in each cell (quintiles of each measure, or its own values when it has few). No model and nothing held
            fixed, so other measures can be behind a pattern here. Faded cells hold under 30 rows.</p>`;
      }
    }
    body.innerHTML = html;
  }

  function scaleLegend(max) {
    return `<div class="tgd-scale"><span>0%</span><span class="ramp" style="background:linear-gradient(90deg, rgba(var(--tgd-rate),.06), rgba(var(--tgd-rate),.9))"></span><span>${pct(max)}</span></div>`;
  }

  function loadPair() {
    const a = $("tgd-pair-x").value, b = $("tgd-pair-y").value;
    if (!a || !b) { return; }
    if (a === b) { $("tgd-pair-body").innerHTML = `<div class="tgd-empty">Pick two different measures.</div>`; return; }
    $("tgd-pair-body").innerHTML = `<div class="tgd-empty">Computing…</div>`;
    fetch(url({ mode: "pair", a, b }), { credentials: "same-origin" })
      .then(res => res.json())
      .then(data => {
        if (data.error) { $("tgd-pair-body").innerHTML = `<div class="tgd-empty">${esc(data.error)}</div>`; return; }
        state.pair = data; renderPair();
      });
  }

  // ------------------------------------------------------------ 4. rules
  function renderRules(r) {
    const ru = r.rules, box = $("tgd-rules");
    $("tgd-rules-section").hidden = false;
    if (!ru.available) { box.innerHTML = `<div class="tgd-empty">${esc(ru.why)}</div>`; return; }
    if (ru.leaves.length < 2) {
      box.innerHTML = `<div class="tgd-empty">No split passed the bar (p &lt; 0.001, ≥ ${ru.min_leaf} rows per group): nothing here
        separates rows that go wrong from rows that don't strongly enough to call it a slice.</div>`;
      return;
    }
    if (members) { members.close(); }
    const maxShare = Math.max(...ru.leaves.map(l => l.share_events || 0)) || 1;
    box.innerHTML = `<table class="tgd-rules"><thead><tr>
        <th>#</th><th>Slice</th><th>${esc(rateNoun())} (95% range; dashed = average ${pct(ru.baseline)})</th>
        <th class="num">Rows</th><th>Share of all ${esc(noun())}</th><th class="num">× average</th>${members ? "<th></th>" : ""}</tr></thead><tbody>
      ${ru.leaves.map((l, i) => {
        const conds = l.conditions.map(c => `<span class="cond">${esc(c)}</span>`).join(`<span class="and">and</span>`);
        const t = `<b>${pct(l.rate)}</b> ${esc(noun())} <span class="q">(95%: ${pct(l.low)}–${pct(l.high)})</span><br>${l.events} of ${l.n} rows`;
        return `<tr class="${i === 0 && (l.lift || 0) >= 1.3 ? "top" : ""}">
          <td class="num">${i + 1}</td>
          <td>${conds}</td>
          <td><div class="meter" data-tip="${esc(t)}"><div class="fill" style="width:${(l.rate || 0) * 100}%"></div>
            <div class="ci" style="left:${(l.low || 0) * 100}%;width:${((l.high || 0) - (l.low || 0)) * 100}%"></div>
            <div class="avg" style="left:${ru.baseline * 100}%"></div></div></td>
          <td class="num">${l.n.toLocaleString()} <span class="tgd-badge">${pct(l.share_rows)}</span></td>
          <td><div class="meter share" data-tip="${esc(`${pct(l.share_events)} of every ${noun()} row is in this slice`)}"><div class="fill" style="width:${(l.share_events || 0) / maxShare * 100}%"></div></div>
            <span class="cap">${pct(l.share_events)}</span></td>
          <td class="num"><b>${l.lift !== null ? l.lift.toFixed(2) + "×" : "—"}</b></td>
          ${members ? `<td><button type="button" class="button tgd-show" data-rule="${i}">Show</button></td>` : ""}</tr>`;
      }).join("")}</tbody></table>
      <p class="cap">Fitted on ${ru.rows.toLocaleString()} rows; each group holds at least ${ru.min_leaf}. Rate bars run 0–100%.</p>`;
    if (!members) { return; }
    const table = box.querySelector("table.tgd-rules");
    box.querySelectorAll(".tgd-show").forEach(btn => btn.addEventListener("click", () => {
      const row = btn.closest("tr"), was = row.classList.contains("open");
      members.close();
      if (was) { return; }
      const leaf = ru.leaves[Number(btn.dataset.rule)];
      row.classList.add("open");
      btn.textContent = "Hide";
      members.open(table, {
        title: `#${Number(btn.dataset.rule) + 1} ${leaf.conditions.join(" and ")}`,
        params: { mode: "members", rule: btn.dataset.rule, population: state.population, class: state.cls },
        onClose: () => { row.classList.remove("open"); btn.textContent = "Show"; },
      });
    }));
  }

  // ------------------------------------------------------------ 5. correlation
  function renderCorr(r) {
    const c = r.correlation, box = $("tgd-corr");
    $("tgd-corr-section").hidden = false;
    if (c.labels.length < 2) { box.innerHTML = `<div class="tgd-empty">Needs at least one numeric measure.</div>`; return; }
    const k = c.labels.length;
    let html = `<div class="tgd-heat-wrap"><table class="tgd-heat"><thead><tr><th></th>`
      + c.labels.map((l, i) => `<th class="${i === k - 1 ? "outcome" : ""}">${esc(l)}</th>`).join("") + `</tr></thead><tbody>`;
    for (let i = 0; i < k; i++) {
      html += `<tr class="${i === k - 1 ? "outcome" : ""}"><th>${esc(c.labels[i])}</th>`;
      for (let j = 0; j < k; j++) {
        const v = c.rho[i][j];
        if (i === j) { html += `<td class="diag">—</td>`; continue; }
        const bg = v === null ? "transparent"
          : `rgba(var(${v < 0 ? "--tgd-neg" : "--tgd-pos"}), ${(0.04 + 0.86 * Math.min(1, Math.abs(v))).toFixed(3)})`;
        const t = `<b>${esc(c.labels[i])}</b> vs <b>${esc(c.labels[j])}</b><br>ρ = <b>${v === null ? "—" : v.toFixed(2)}</b>`
          + ` <span class="q">over ${c.n[i][j].toLocaleString()} rows measured on both</span>`
          + (v !== null && Math.abs(v) >= 0.5 && i < k - 1 && j < k - 1 ? `<br>Tangled: their separate trends partly show each other.` : "");
        html += `<td class="${(i === k - 1 || j === k - 1) ? "outcome" : ""}" style="background:${bg}" data-tip="${esc(t)}">${v === null ? "·" : v.toFixed(2)}</td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table></div>
      <div class="tgd-scale"><span>−1</span><span class="ramp" style="background:linear-gradient(90deg, rgba(var(--tgd-neg),.9), rgba(var(--tgd-neg),.04) 50%, rgba(var(--tgd-pos),.04) 50%, rgba(var(--tgd-pos),.9))"></span><span>+1</span></div>`;
    html += c.tangled.length
      ? `<p class="cap"><b>Tangled pairs:</b> ${c.tangled.map(p => `${esc(p.a)} &amp; ${esc(p.b)} (ρ ${p.rho.toFixed(2)})`).join(" · ")}. Read their trends in section 1 with care.</p>`
      : `<p class="cap">No pair of measures has |ρ| ≥ 0.5, so the section 1 trends are not badly mixed up with each other.</p>`;
    box.innerHTML = html;
  }

  // ------------------------------------------------------------ notes
  function renderNotes(r) {
    const items = [];
    (r.notes || []).forEach(n => items.push(esc(n)));
    (r.skipped || []).forEach(s => items.push(`<b>${esc(s.label)}</b>: ${esc(s.why)}`));
    const seen = new Set();
    [...(r.regression.left_out || []), ...(r.model.left_out || [])].forEach(s => {
      if (seen.has(s.label)) { return; }
      seen.add(s.label);
      items.push(`<b>${esc(s.label)}</b> is in the trends but not the models: ${esc(s.why)}`);
    });
    if (state.population === "false_alarm") {
      items.push("Crowding 0 means a frame with no ground truth at all, where every kept prediction is a false alarm by definition. Those frames get their own row (\u201ccrowding 0 — empty frame\u201d) in the models, and the crowding trend covers only frames that have objects.");
    }
    $("tgd-notes").innerHTML = items.map(i => `<li>${i}</li>`).join("");
    $("tgd-notes-section").hidden = !items.length;
  }

  // ------------------------------------------------------------ load
  function url(extra) {
    const params = new URLSearchParams({ population: state.population, class: state.cls, ...(extra || {}) });
    return BASE + "&" + params.toString();
  }

  function load() {
    const seq = ++state.seq, status = $("tgd-status");
    status.textContent = "Fitting models…";
    status.classList.add("busy");
    $("tgd-error").hidden = true;
    const started = performance.now();
    fetch(url(), { credentials: "same-origin" })
      .then(res => res.json())
      .then(r => {
        if (seq !== state.seq) { return; }
        status.classList.remove("busy");
        if (r.error) {
          $("tgd-error").textContent = r.error;
          $("tgd-error").hidden = false;
          status.textContent = "";
          return;
        }
        state.report = r;
        if (window.TagGlossary) { window.TagGlossary.add(r.glossary); }
        const select = $("tgd-class");
        if (select.options.length <= 1) {
          r.classes.forEach(c => { const o = document.createElement("option"); o.value = c.id; o.textContent = c.name; select.appendChild(o); });
          select.value = state.cls;
        }
        status.textContent = `${r.rows.toLocaleString()} rows · ${r.population_label}${r.class_name ? " · " + r.class_name : ""} · ${((performance.now() - started) / 1000).toFixed(1)} s`;
        renderSummary(r);
        renderTrends(r);
        renderForest(r);
        renderGam(r);
        renderModel(r);
        loadBands(r);
        renderRules(r);
        renderCorr(r);
        renderNotes(r);
      })
      .catch(err => {
        if (seq !== state.seq) { return; }
        status.classList.remove("busy");
        status.textContent = "";
        $("tgd-error").textContent = "Could not load the analysis: " + err;
        $("tgd-error").hidden = false;
      });
  }

  root.querySelectorAll("[data-population]").forEach(btn => btn.addEventListener("click", () => {
    if (btn.classList.contains("on")) { return; }
    root.querySelectorAll("[data-population]").forEach(b => b.classList.toggle("on", b === btn));
    state.population = btn.dataset.population;
    load();
  }));
  $("tgd-class").addEventListener("change", ev => { state.cls = ev.target.value; load(); });
  root.querySelectorAll("[data-pair-view]").forEach(btn => btn.addEventListener("click", () => {
    root.querySelectorAll("[data-pair-view]").forEach(b => b.classList.toggle("on", b === btn));
    state.pairView = btn.dataset.pairView;
    renderPair();
  }));
  $("tgd-pair-x").addEventListener("change", loadPair);
  $("tgd-pair-y").addEventListener("change", loadPair);
  load();
})();
