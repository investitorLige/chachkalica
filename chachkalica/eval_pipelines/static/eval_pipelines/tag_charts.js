/* Chart builders for tag analytics and the eval compare page.
 *
 * Every chart here is a pure function of a payload from training.services.
 * tag_curves plus the current theme, mounted through `mount()` so a theme
 * switch can rebuild them all from the same payload: colours are read from
 * CSS tokens at build time, never baked in.
 *
 * Rules the builders keep, so the two pages read as one system:
 *   - one y axis per chart, and every rate on a fixed 0..1 scale -- a curve
 *     that fills the plot whatever its range makes a 0.02 wobble look like a
 *     cliff;
 *   - series colours in fixed slot order, assigned by the entity's position
 *     in its own list, never by rank;
 *   - curves are bare lines: the 95% interval is in the tooltip, not drawn;
 *   - a chart with numeric axes zooms by dragging a box over it, and a
 *     double-click puts it back;
 *   - text in ink tokens, never in a series colour.
 */
(function () {
  "use strict";
  if (typeof Chart === "undefined") { return; }

  // ------------------------------------------------------------- theme
  const mounted = [];

  function token(name, fallback) {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
  }

  function theme() {
    const series = [];
    for (let slot = 1; slot <= 8; slot++) { series.push(token("--tgc-series-" + slot, "#2a78d6")); }
    return {
      series,
      text: token("--body-fg", "#333"),
      quiet: token("--body-quiet-color", "#666"),
      grid: token("--tgc-grid", "rgba(0,0,0,.08)"),
      surface: token("--body-bg", "#fff"),
    };
  }

  function alpha(color, amount) {
    const hex = color.replace("#", "");
    if (hex.length !== 6) { return color; }
    const [r, g, b] = [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16));
    return "rgba(" + r + "," + g + "," + b + "," + amount + ")";
  }

  function mount(canvas, build) {
    if (!canvas) { return; }
    const existing = mounted.find(entry => entry.canvas === canvas);
    if (existing) {
      existing.build = build;
      existing.chart.destroy();
      existing.chart = new Chart(canvas, build(theme()));
      return;
    }
    mounted.push({ canvas, build, chart: new Chart(canvas, build(theme())) });
  }

  function rebuildAll() {
    const current = theme();
    mounted.forEach(entry => {
      if (!document.body.contains(entry.canvas)) { return; }
      entry.chart.destroy();
      entry.chart = new Chart(entry.canvas, entry.build(current));
    });
  }
  new MutationObserver(rebuildAll).observe(document.documentElement,
    { attributes: true, attributeFilter: ["data-theme"] });
  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rebuildAll);
  }

  // ----------------------------------------------------------- format
  const fixed = (value, digits) => value === null || value === undefined
    ? "—" : Number(value).toFixed(digits === undefined ? 3 : digits);

  function percent(value) {
    if (value === null || value === undefined) { return "—"; }
    const p = value * 100;
    return (p >= 10 ? p.toFixed(0) : p >= 1 ? p.toFixed(1) : p.toFixed(2)) + "%";
  }

  /* How a measure's x values read: pixels as whole pixels, fractions of the
     frame as percentages, everything else as a plain number. */
  function xFormatter(curve) {
    if (curve.x_format === "px") {
      return value => (value === null || value === undefined ? "\u2014" : Math.round(value) + " px");
    }
    if (curve.x_format === "fraction" || curve.scale === "log") { return percent; }
    if (curve.mode === "discrete") {
      return value => (value === null || value === undefined ? "\u2014" : String(Math.round(value)));
    }
    return value => {
      if (value === null || value === undefined) { return "—"; }
      return Math.abs(value) >= 20 ? Number(value).toFixed(0) : Number(value).toFixed(2).replace(/\.?0+$/, "");
    };
  }

  /* One side of a box: whole pixels, or a share of the frame. */
  function sideFormat(curve) {
    return curve.x_format === "px"
      ? (value => Math.round(value) + " px") : percent;
  }

  /* A log axis gets its ticks at 1, 2 and 5 of each decade, chosen here:
     left to itself Chart.js labels whatever mantissas it likes, often two. */
  function decadeTicks(scale) {
    const ticks = [];
    if (!(scale.min > 0) || !(scale.max > scale.min)) { return; }
    for (let e = Math.floor(Math.log10(scale.min)); e <= Math.ceil(Math.log10(scale.max)); e++) {
      [1, 2, 5].forEach(m => {
        const v = m * Math.pow(10, e);
        if (v >= scale.min && v <= scale.max) { ticks.push({ value: v }); }
      });
    }
    // Zoomed inside one decade there may be no 1-2-5 left to label; Chart.js's
    // own ticks are better than an unlabelled axis.
    if (ticks.length < 2) { return; }
    scale.ticks = ticks;
  }

  /* A discrete measure's axis is padded half a step either side so its end
     points are not on the frame; ticks then belong on the integers, not on
     the padded bounds Chart.js would otherwise start counting from. */
  function integerTicks(scale) {
    const ticks = [];
    for (let v = Math.ceil(scale.min); v <= Math.floor(scale.max); v++) { ticks.push({ value: v }); }
    scale.ticks = ticks;
  }

  // ---------------------------------------------------------- plugins
  /* Vertical rules at x (thresholds, cut points, "all" on a bar chart) and
     horizontal ones at y (the whole-population reference on a curve). */
  const rules = {
    id: "tgcRules",
    afterDatasetsDraw(chart, _args, options) {
      const { ctx, chartArea } = chart;
      if (!chartArea) { return; }
      const items = options.items || [];
      items.forEach(rule => {
        ctx.save();
        ctx.strokeStyle = rule.color;
        ctx.lineWidth = rule.width || 1;
        ctx.fillStyle = options.text || rule.color;
        ctx.font = "11px system-ui, -apple-system, Segoe UI, sans-serif";
        ctx.beginPath();
        if (rule.x !== undefined && rule.x !== null) {
          const px = chart.scales.x.getPixelForValue(rule.x);
          if (!(px >= chartArea.left - 0.5 && px <= chartArea.right + 0.5)) { ctx.restore(); return; }
          ctx.moveTo(px, chartArea.top);
          ctx.lineTo(px, chartArea.bottom);
          ctx.stroke();
          if (rule.label) {
            const width = ctx.measureText(rule.label).width;
            const flip = px + width + 8 > chartArea.right;
            ctx.textAlign = flip ? "right" : "left";
            const y = rule.above ? chartArea.top - 5 : chartArea.top + 11 + (rule.row || 0) * 13;
            ctx.fillText(rule.label, px + (flip ? -4 : 4), y);
          }
        } else if (rule.y !== undefined && rule.y !== null) {
          const py = chart.scales.y.getPixelForValue(rule.y);
          if (!(py >= chartArea.top - 0.5 && py <= chartArea.bottom + 0.5)) { ctx.restore(); return; }
          ctx.moveTo(chartArea.left, py);
          ctx.lineTo(chartArea.right, py);
          ctx.stroke();
          if (rule.label) {
            ctx.textAlign = "right";
            ctx.fillText(rule.label, chartArea.right - 4, py - 4);
          }
        }
        ctx.restore();
      });
    },
  };

  /* Interval whiskers on a horizontal bar chart: dataset.whiskers[i] = [lo, hi]. */
  const whiskers = {
    id: "tgcWhiskers",
    afterDatasetsDraw(chart, _args, options) {
      const { ctx } = chart;
      chart.data.datasets.forEach((dataset, index) => {
        if (!dataset.whiskers) { return; }
        const meta = chart.getDatasetMeta(index);
        meta.data.forEach((bar, i) => {
          const range = dataset.whiskers[i];
          if (!range || range[0] === null || range[1] === null) { return; }
          const x0 = chart.scales.x.getPixelForValue(range[0]);
          const x1 = chart.scales.x.getPixelForValue(range[1]);
          ctx.save();
          ctx.strokeStyle = options.color;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(x0, bar.y); ctx.lineTo(x1, bar.y);
          ctx.moveTo(x0, bar.y - 4); ctx.lineTo(x0, bar.y + 4);
          ctx.moveTo(x1, bar.y - 4); ctx.lineTo(x1, bar.y + 4);
          ctx.stroke();
          ctx.restore();
        });
      });
    },
  };
  /* Drag a box over the plot to zoom into it; a mostly flat drag zooms x
     only, a mostly tall one y only. Double-click returns to the full view.
     Only numeric axes zoom: a chart with a category axis is left alone. */
  const DRAG_MIN = 6;
  const zoom = {
    id: "tgcZoom",
    afterInit(chart) {
      const canvas = chart.canvas;
      const state = { start: null, end: null, home: null };
      chart.$tgcZoom = state;
      const at = event => {
        const rect = canvas.getBoundingClientRect();
        return { x: event.clientX - rect.left, y: event.clientY - rect.top };
      };
      const clamp = point => {
        const area = chart.chartArea;
        return { x: Math.min(Math.max(point.x, area.left), area.right),
                 y: Math.min(Math.max(point.y, area.top), area.bottom) };
      };
      const inside = point => {
        const area = chart.chartArea;
        return area && point.x >= area.left && point.x <= area.right
          && point.y >= area.top && point.y <= area.bottom;
      };
      state.down = event => {
        state.dragged = false;
        if (event.button !== 0 || !zoomable(chart)) { return; }
        const point = at(event);
        if (!inside(point)) { return; }
        state.start = state.end = point;
        event.preventDefault();
      };
      state.move = event => {
        if (!state.start) { return; }
        state.end = clamp(at(event));
        chart.draw();
      };
      state.up = () => {
        if (!state.start) { return; }
        const { start, end } = state;
        state.start = state.end = null;
        const dx = Math.abs(end.x - start.x);
        const dy = Math.abs(end.y - start.y);
        if (dx < DRAG_MIN && dy < DRAG_MIN) { chart.draw(); return; }
        // The browser still fires a click after a drag; a picker must not
        // read the end of a zoom as a choice.
        state.dragged = true;
        const ranges = {};
        if (dx >= DRAG_MIN) { ranges.x = [start.x, end.x]; }
        if (dy >= DRAG_MIN) { ranges.y = [start.y, end.y]; }
        zoomTo(chart, ranges);
      };
      state.reset = () => {
        if (!state.home) { return; }
        Object.entries(state.home).forEach(([id, bounds]) => {
          chart.options.scales[id].min = bounds.min;
          chart.options.scales[id].max = bounds.max;
        });
        state.home = null;
        chart.update("none");
      };
      canvas.addEventListener("mousedown", state.down);
      window.addEventListener("mousemove", state.move);
      window.addEventListener("mouseup", state.up);
      canvas.addEventListener("dblclick", state.reset);
    },
    afterDraw(chart) {
      const state = chart.$tgcZoom;
      if (!state) { return; }
      const { ctx, chartArea } = chart;
      if (state.start && state.end) {
        const x = Math.min(state.start.x, state.end.x);
        const y = Math.min(state.start.y, state.end.y);
        const w = Math.abs(state.end.x - state.start.x);
        const h = Math.abs(state.end.y - state.start.y);
        // A flat drag zooms x only, so show it as a full-height strip.
        const box = h < DRAG_MIN ? [x, chartArea.top, w, chartArea.bottom - chartArea.top]
          : w < DRAG_MIN ? [chartArea.left, y, chartArea.right - chartArea.left, h]
          : [x, y, w, h];
        ctx.save();
        ctx.fillStyle = "rgba(42,120,214,0.12)";
        ctx.strokeStyle = "rgba(42,120,214,0.6)";
        ctx.lineWidth = 1;
        ctx.fillRect(...box);
        ctx.strokeRect(...box);
        ctx.restore();
      }
      if (state.home && chartArea) {
        ctx.save();
        ctx.font = "11px system-ui, -apple-system, Segoe UI, sans-serif";
        ctx.fillStyle = chart.options.plugins.tgcRules ? chart.options.plugins.tgcRules.text : "#888";
        ctx.textAlign = "right";
        ctx.fillText("double-click to reset zoom", chartArea.right - 4, chartArea.bottom - 6);
        ctx.restore();
      }
    },
    beforeDestroy(chart) {
      const state = chart.$tgcZoom;
      if (!state) { return; }
      chart.canvas.removeEventListener("mousedown", state.down);
      window.removeEventListener("mousemove", state.move);
      window.removeEventListener("mouseup", state.up);
      chart.canvas.removeEventListener("dblclick", state.reset);
    },
  };

  function zoomable(chart) {
    const scales = ["x", "y"].map(id => chart.scales[id]).filter(Boolean);
    return scales.length > 0
      && scales.every(scale => scale.type === "linear" || scale.type === "logarithmic");
  }

  function zoomTo(chart, ranges) {
    const state = chart.$tgcZoom;
    if (!state.home) {
      state.home = {};
      ["x", "y"].forEach(id => {
        const options = chart.options.scales[id];
        if (options) { state.home[id] = { min: options.min, max: options.max }; }
      });
    }
    Object.entries(ranges).forEach(([id, pixels]) => {
      const scale = chart.scales[id];
      if (!scale || !chart.options.scales[id]) { return; }
      const values = pixels.map(pixel => scale.getValueForPixel(pixel));
      chart.options.scales[id].min = Math.min(...values);
      chart.options.scales[id].max = Math.max(...values);
    });
    chart.update("none");
  }

  /* The x range whose members are open below the chart, shaded on every
     chart of that tag. Kept on the canvas rather than in the options so it
     survives a rebuild (a metric switch, a theme change). */
  const band = {
    id: "tgcBand",
    beforeDatasetsDraw(chart) {
      const range = chart.canvas.$tgcBand;
      const { ctx, chartArea, scales } = chart;
      if (!range || !chartArea || !scales.x) { return; }
      let x0 = scales.x.getPixelForValue(range.lo);
      let x1 = scales.x.getPixelForValue(range.hi);
      if (!(Number.isFinite(x0) && Number.isFinite(x1))) { return; }
      if (Math.abs(x1 - x0) < 8) { const mid = (x0 + x1) / 2; x0 = mid - 4; x1 = mid + 4; }
      x0 = Math.max(chartArea.left, Math.min(x0, x1));
      x1 = Math.min(chartArea.right, Math.max(x0, x1));
      if (x1 <= x0) { return; }
      ctx.save();
      ctx.fillStyle = alpha(theme().series[0], 0.16);
      ctx.fillRect(x0, chartArea.top, x1 - x0, chartArea.bottom - chartArea.top);
      ctx.restore();
    },
  };

  Chart.register(rules, whiskers, zoom, band);

  /* Shade [lo, hi] on these canvases, or clear it with lo === null. */
  function highlight(canvases, lo, hi) {
    canvases.forEach(canvas => {
      if (!canvas) { return; }
      canvas.$tgcBand = lo === null || lo === undefined ? null : { lo, hi };
      const chart = Chart.getChart(canvas);
      if (chart) { chart.draw(); }
    });
  }

  /* Wire a chart for picking: a click that was not the end of a drag goes to
     `pick(event, elements, chart)`, and the cursor says where one would land. */
  function pickable(options, pick, hoverable) {
    if (!pick) { return; }
    options.onClick = (event, elements, chart) => {
      if (chart.$tgcZoom && chart.$tgcZoom.dragged) { chart.$tgcZoom.dragged = false; return; }
      pick(event, elements, chart);
    };
    options.onHover = (event, elements, chart) => {
      chart.canvas.style.cursor = hoverable(event, elements, chart) ? "pointer" : "";
    };
  }

  // ---------------------------------------------------------- options
  const AXIS_WIDTH = 46;

  function axis(t, extra) {
    return Object.assign({
      grid: { color: t.grid, drawTicks: false },
      border: { color: t.grid },
      ticks: { color: t.quiet, font: { size: 11 }, padding: 6, maxTicksLimit: 7 },
      title: { display: false, color: t.quiet, font: { size: 11 } },
    }, extra || {});
  }

  function titled(text) { return { display: Boolean(text), text, font: { size: 11 } }; }

  function rateAxis(t, title) {
    return axis(t, {
      min: 0, max: 1,
      title: Object.assign(titled(title), { color: t.quiet }),
      afterFit(scale) { scale.width = AXIS_WIDTH; },
    });
  }

  function base(t, legend) {
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      normalized: true,
      interaction: { mode: "nearest", axis: "x", intersect: false },
      layout: { padding: { top: 4, right: 6 } },
      plugins: {
        legend: {
          display: legend !== false,
          align: "start",
          labels: {
            color: t.text, boxWidth: 14, boxHeight: 3, padding: 12, font: { size: 11 },
            filter: item => !String(item.text).startsWith("__"),
          },
        },
        tooltip: {
          backgroundColor: t.surface, titleColor: t.text, bodyColor: t.text, footerColor: t.quiet,
          borderColor: t.grid, borderWidth: 1, padding: 9, boxPadding: 4,
          titleFont: { size: 12, weight: "600" }, bodyFont: { size: 12 }, footerFont: { size: 11 },
          filter: item => !String(item.dataset.label).startsWith("__"),
        },
        tgcRules: { items: [], text: t.quiet },
        tgcWhiskers: { color: t.text },
      },
    };
  }

  function line(label, color, points, extra) {
    return Object.assign({
      label, data: points, borderColor: color, backgroundColor: color,
      borderWidth: 2, pointRadius: 0, pointHoverRadius: 5, pointHitRadius: 10,
      pointBorderColor: "transparent", tension: 0.25, spanGaps: false,
    }, extra || {});
  }

  function zip(xs, ys) {
    const out = [];
    for (let i = 0; i < xs.length; i++) { out.push({ x: xs[i], y: ys[i] }); }
    return out;
  }

  // ---------------------------------------------- measure curve (one tag)
  function rangeOf(curve) {
    const dist = curve.distribution || {};
    const xs = (dist.edges && dist.edges.length ? dist.edges : (dist.values || []))
      .concat(curve.points.map(p => p.x))
      .filter(x => x !== null && (curve.scale !== "log" || x > 0));
    if (!xs.length) { return {}; }
    let min = Math.min.apply(null, xs);
    let max = Math.max.apply(null, xs);
    if (curve.mode === "discrete") {
      min -= 0.5; max += 0.5;
    }
    return { min, max };
  }

  /* `onPick({point, lo, hi})`, when given, is called with the clicked point's
     index into curve.points and its bin's bounds. */
  function measureCurve(canvas, curve, metric, population, onPick) {
    const labels = Object.fromEntries(curve.metrics);
    mount(canvas, t => {
      const log = curve.scale === "log";
      const format = xFormatter(curve);
      const usable = curve.points.map((p, i) => Object.assign({ i }, p))
        .filter(p => p[metric] && p[metric].value !== null && (!log || p.x > 0));
      const color = t.series[0];
      const datasets = [];
      datasets.push(line(labels[metric] + " by " + curve.label, color, usable.map(p => ({
        x: p.x, y: p[metric].value, n: p.n, lo: p.lo, hi: p.hi, i: p.i,
        low: p[metric].low, high: p[metric].high, w: p.w, h: p.h,
      })), { pointRadius: curve.mode === "discrete" ? 4 : 0 }));

      // The other half of the box-size story, on the same axis and scale.
      const companion = curve.companion;
      let legend = false;
      if (metric === "recall" && companion && companion.available) {
        const other = t.series[1];
        const points = companion.points.filter(p => p.precision.value !== null && p.x > 0);
        datasets.push(line("precision by predicted box size", other, points.map(p => ({
          x: p.x, y: p.precision.value, n: p.n, lo: p.lo, hi: p.hi,
          low: p.precision.low, high: p.precision.high, predictions: true,
        }))));
        datasets[0].label = "recall by labelled box size";
        legend = true;
      }

      const options = base(t, legend);
      const range = rangeOf(curve);
      options.scales = {
        x: axis(t, {
          type: log ? "logarithmic" : "linear", min: range.min, max: range.max,
          ticks: Object.assign(axis(t).ticks, {
            callback: value => format(Number(value)),
            maxTicksLimit: log ? 30 : 8, autoSkip: !log, maxRotation: 0,
          }),
          afterBuildTicks: curve.mode === "discrete" ? integerTicks : log ? decadeTicks : undefined,
        }),
        y: rateAxis(t, labels[metric]),
      };
      const overall = curve.overall && curve.overall[metric] ? curve.overall[metric].value : null;
      if (overall !== null && overall !== undefined) {
        options.plugins.tgcRules.items.push({ y: overall, color: t.quiet,
          label: "all " + (curve.kind === "box" ? "boxes" : curve.kind === "person" ? "people" : "frames")
            + " " + fixed(overall) });
      }
      options.plugins.tooltip.callbacks = {
        title(items) {
          const raw = items[0].raw;
          return curve.label + " " + format(raw.x)
            + (raw.lo !== raw.hi ? "  (bin " + format(raw.lo) + "–" + format(raw.hi) + ")" : "");
        },
        label(item) {
          const raw = item.raw;
          const interval = raw.low !== null && raw.low !== undefined
            ? "  (95% " + fixed(raw.low) + "–" + fixed(raw.high) + ")" : "";
          return " " + item.dataset.label + ": " + fixed(raw.y) + interval;
        },
        footer(items) {
          const lines = items.map(item => "n = " + item.raw.n + " "
            + (item.raw.predictions ? "predictions" : population));
          const shape = items.find(item => item.raw.w !== undefined && item.raw.w !== null);
          if (shape) {
            lines.push("typical box " + sideFormat(curve)(shape.raw.w) + " wide × "
              + sideFormat(curve)(shape.raw.h) + " tall");
          }
          if (onPick) { lines.push("click to see these " + population); }
          return lines.join("\n");
        },
      };
      // Only the labelled-side curve picks: the companion's points are
      // predictions, which no member list is drawn from.
      const own = elements => elements.find(e => e.datasetIndex === 0);
      pickable(options, (_event, elements, chart) => {
        const hit = own(elements);
        if (!hit) { return; }
        const raw = chart.data.datasets[0].data[hit.index];
        onPick({ point: raw.i, lo: raw.lo, hi: raw.hi });
      }, (_event, elements) => Boolean(own(elements)));
      return { type: "line", data: { datasets }, options };
    });
  }

  /* Which distribution bar sits under pixel x, as {bar, lo, hi, count}. */
  function barAt(chart, curve, x) {
    const dist = curve.distribution || {};
    const value = chart.scales.x.getValueForPixel(x);
    if (!Number.isFinite(value)) { return null; }
    if (curve.mode === "discrete") {
      const values = dist.values || [];
      if (!values.length) { return null; }
      const distance = v => curve.scale === "log" ? Math.abs(Math.log(v / value)) : Math.abs(v - value);
      const bar = values.reduce((best, v, i) => (distance(v) < distance(values[best]) ? i : best), 0);
      return { bar, lo: values[bar], hi: values[bar], count: dist.counts[bar] };
    }
    const edges = dist.edges || [];
    for (let bar = 0; bar < edges.length - 1; bar++) {
      if (value >= edges[bar] && (value < edges[bar + 1] || bar === edges.length - 2 && value <= edges[bar + 1])) {
        return { bar, lo: edges[bar], hi: edges[bar + 1], count: dist.counts[bar] };
      }
    }
    return null;
  }

  /* The measure's own distribution, under its curve on the same x range.
     `onPick({bar, lo, hi, count})`, when given, is called with the clicked bar. */
  function measureHistogram(canvas, curve, onPick) {
    mount(canvas, t => {
      const log = curve.scale === "log";
      const format = xFormatter(curve);
      const dist = curve.distribution || {};
      const range = rangeOf(curve);
      const fill = alpha(t.quiet, 0.28);
      let dataset;
      if (curve.mode === "discrete") {
        dataset = { type: "bar", label: "count", data: zip(dist.values || [], dist.counts || []),
                    backgroundColor: fill, borderRadius: 3, barPercentage: 0.6,
                    categoryPercentage: 1 };
      } else {
        const edges = dist.edges || [];
        const counts = dist.counts || [];
        const points = edges.map((edge, i) => ({ x: edge, y: i < counts.length ? counts[i] : counts[counts.length - 1] }));
        dataset = { type: "line", label: "count", data: points, stepped: "before",
                    borderColor: alpha(t.quiet, 0.7), borderWidth: 1, backgroundColor: fill,
                    fill: "origin", pointRadius: 0, pointHitRadius: 6 };
      }
      const options = base(t, false);
      options.interaction = { mode: "nearest", axis: "x", intersect: false };
      options.scales = {
        x: axis(t, { type: log ? "logarithmic" : "linear", min: range.min, max: range.max,
                     offset: false, ticks: { display: false }, grid: { display: false } }),
        y: axis(t, { beginAtZero: true, ticks: { display: false }, grid: { display: false },
                     afterFit(scale) { scale.width = AXIS_WIDTH; } }),
      };
      // Where the tercile buckets the tables use were cut, for reading one
      // against the other.
      (curve.cuts || []).forEach((cut, position) => {
        if (cut.max === null || position === curve.cuts.length - 1 || curve.mode === "discrete") { return; }
        options.plugins.tgcRules.items.push({ x: cut.max, color: alpha(t.text, 0.45), row: position,
          label: cut.value + " | " + (curve.cuts[position + 1] || {}).value });
      });
      options.plugins.tooltip.callbacks = {
        title: items => curve.label + " ≥ " + format(items[0].raw.x),
        label: item => " " + item.raw.y + " in this bin",
        footer: () => (onPick ? "click to see them" : ""),
      };
      pickable(options, (event, _elements, chart) => {
        const hit = barAt(chart, curve, event.x);
        if (hit && hit.count) { onPick(hit); }
      }, (event, _elements, chart) => {
        const hit = barAt(chart, curve, event.x);
        return Boolean(hit && hit.count);
      });
      return { type: dataset.type, data: { datasets: [dataset] }, options };
    });
  }

  /* Every labelled box at its width and height, found or missed. Both axes
     share one log range so the dashed diagonal is a square box: dots above
     it are tall, below it wide. Misses are drawn last so they sit on top. */
  function boxShape(canvas, data) {
    mount(canvas, t => {
      const format = sideFormat(data);
      const sides = data.boxes.flatMap(b => [b.w, b.h]).filter(v => v > 0);
      const min = Math.min.apply(null, sides) / 1.15;
      const max = Math.max.apply(null, sides) * 1.15;
      const dots = (found, color, label) => ({
        type: "scatter", label, backgroundColor: alpha(color, 0.6), borderColor: "transparent",
        pointRadius: 3, pointHoverRadius: 6, pointHitRadius: 4,
        data: data.boxes.filter(b => b.found === found).map(b => ({ x: b.w, y: b.h, cls: b.class, found })),
      });
      const datasets = [
        { type: "line", label: "__square", data: [{ x: min, y: min }, { x: max, y: max }],
          borderColor: alpha(t.quiet, 0.6), borderWidth: 1, borderDash: [4, 4],
          pointRadius: 0, pointHitRadius: 0 },
        dots(true, t.series[0], "found"),
        dots(false, t.series[1], "missed"),
      ];
      const options = base(t, true);
      options.interaction = { mode: "nearest", intersect: true };
      const logAxis = title => axis(t, {
        type: "logarithmic", min, max,
        title: Object.assign(titled(title), { color: t.quiet }),
        ticks: Object.assign(axis(t).ticks, { callback: value => format(Number(value)),
                                               autoSkip: false, maxRotation: 0 }),
        afterBuildTicks: decadeTicks,
      });
      options.scales = { x: logAxis("width"), y: logAxis("height") };
      options.scales.y.afterFit = scale => { scale.width = AXIS_WIDTH + 8; };
      options.plugins.tooltip.callbacks = {
        title: items => format(items[0].raw.x) + " wide × " + format(items[0].raw.y) + " tall",
        label: item => " " + item.raw.cls + " — " + (item.raw.found ? "found" : "missed"),
      };
      return { type: "scatter", data: { datasets }, options };
    });
  }

  // ------------------------------------------------- confidence (one eval)
  function confidenceLines(canvas, data, mode) {
    mount(canvas, t => {
      const xs = data.thresholds;
      let datasets;
      if (mode === "classes") {
        datasets = data.per_class.slice(0, 8).map((entry, i) =>
          line(entry.class_name, t.series[i], zip(xs, entry.f1)));
      } else {
        datasets = [
          line("precision", t.series[0], zip(xs, data.overall.precision)),
          line("recall", t.series[1], zip(xs, data.overall.recall)),
          line("F1", t.series[2], zip(xs, data.overall.f1)),
        ];
      }
      const options = base(t, true);
      options.scales = {
        x: axis(t, { type: "linear", min: data.score_floor, max: 1,
                     title: Object.assign(titled("confidence threshold"), { color: t.quiet }) }),
        y: rateAxis(t, mode === "classes" ? "F1" : ""),
      };
      options.plugins.tgcRules.items.push({ x: data.score_threshold, color: t.text,
        label: "eval " + fixed(data.score_threshold, 2) });
      if (data.best && mode !== "classes") {
        options.plugins.tgcRules.items.push({ x: data.best.threshold, color: t.series[2], row: 1,
          label: "best F1 " + fixed(data.best.f1) + " @ " + fixed(data.best.threshold, 2) });
      }
      options.plugins.tooltip.callbacks = {
        title: items => "confidence ≥ " + fixed(items[0].raw.x, 3),
        label: item => " " + item.dataset.label + ": " + fixed(item.raw.y),
        footer: items => {
          const i = items[0].dataIndex;
          return mode === "classes" ? "" : (data.overall.predictions[i] + " predictions kept");
        },
      };
      return { type: "line", data: { datasets }, options };
    });
  }

  function precisionRecall(canvas, data) {
    mount(canvas, t => {
      const datasets = [];
      data.per_class.slice(0, 8).forEach((entry, i) => {
        if (entry.ap50 === null) { return; }
        datasets.push(line(entry.class_name + "  " + (data.ap_label || "AP50") + " " + fixed(entry.ap50),
          t.series[i], zip(entry.pr.recall, entry.pr.precision), { tension: 0 }));
        if (entry.operating) {
          datasets.push({ label: "__op " + entry.class_name, type: "scatter",
            data: [{ x: entry.operating.recall, y: entry.operating.precision }],
            pointRadius: 5, pointHoverRadius: 6, backgroundColor: t.series[i],
            borderColor: t.surface, borderWidth: 2 });
        }
      });
      const options = base(t, true);
      options.interaction = { mode: "nearest", intersect: false };
      options.scales = {
        x: axis(t, { type: "linear", min: 0, max: 1,
                     title: Object.assign(titled("recall"), { color: t.quiet }) }),
        y: rateAxis(t, "precision"),
      };
      options.plugins.tooltip.filter = () => true;
      options.plugins.tooltip.callbacks = {
        title: items => items[0].dataset.label.startsWith("__op")
          ? items[0].dataset.label.slice(5) + " at the eval's threshold" : items[0].dataset.label,
        label: item => " recall " + fixed(item.raw.x) + " · precision " + fixed(item.raw.y),
      };
      return { type: "line", data: { datasets }, options };
    });
  }

  function scoreHistogram(canvas, data) {
    mount(canvas, t => {
      const edges = data.score_hist.edges;
      const centres = edges.slice(0, -1).map((edge, i) => (edge + edges[i + 1]) / 2);
      const positive = values => values.map(v => (v > 0 ? v : null));
      const datasets = [
        line("true positives", t.series[0], zip(centres, positive(data.score_hist.true)),
          { stepped: "middle", tension: 0, spanGaps: true }),
        line("false positives", t.series[1], zip(centres, positive(data.score_hist.false)),
          { stepped: "middle", tension: 0, spanGaps: true }),
      ];
      const options = base(t, true);
      options.scales = {
        x: axis(t, { type: "linear", min: data.score_floor, max: 1,
                     title: Object.assign(titled("confidence"), { color: t.quiet }) }),
        y: axis(t, { type: "logarithmic",
                     title: Object.assign(titled("predictions (log)"), { color: t.quiet }),
                     ticks: Object.assign(axis(t).ticks, { callback: v => (v >= 1000 ? (v / 1000) + "k" : String(v)) }),
                     afterBuildTicks: scale => {
                       const ticks = [];
                       for (let v = 1; v <= scale.max * 1.0001; v *= 10) { if (v >= scale.min) { ticks.push({ value: v }); } }
                       scale.ticks = ticks;
                     },
                     afterFit(scale) { scale.width = AXIS_WIDTH; } }),
      };
      options.plugins.tgcRules.items.push({ x: data.score_threshold, color: t.text,
        label: "eval " + fixed(data.score_threshold, 2) });
      options.plugins.tooltip.callbacks = {
        title: items => "confidence " + fixed(items[0].raw.x - 0.0125, 3) + "–" + fixed(items[0].raw.x + 0.0125, 3),
        label: item => " " + item.dataset.label + ": " + (item.raw.y || 0),
      };
      return { type: "line", data: { datasets }, options };
    });
  }

  function iouHistogram(canvas, data) {
    mount(canvas, t => {
      const edges = data.iou_hist.edges;
      const centres = edges.slice(0, -1).map((edge, i) => (edge + edges[i + 1]) / 2);
      const options = base(t, false);
      options.scales = {
        x: axis(t, { type: "linear", min: edges[0], max: 1,
                     title: Object.assign(titled("IoU with the box it matched"), { color: t.quiet }) }),
        y: axis(t, { beginAtZero: true,
                     title: Object.assign(titled("true positives"), { color: t.quiet }),
                     afterFit(scale) { scale.width = AXIS_WIDTH; } }),
      };
      if (data.iou_hist.mean !== null) {
        options.plugins.tgcRules.items.push({ x: data.iou_hist.mean, color: t.text,
          label: "mean " + fixed(data.iou_hist.mean) });
      }
      options.plugins.tooltip.callbacks = {
        title: items => "IoU " + fixed(items[0].raw.x - 0.01, 2) + "–" + fixed(items[0].raw.x + 0.01, 2),
        label: item => " " + item.raw.y + " boxes",
      };
      return { type: "bar", data: { datasets: [{
        label: "true positives", data: zip(centres, data.iou_hist.counts),
        backgroundColor: t.series[0], borderRadius: 3, barPercentage: 0.86, categoryPercentage: 1,
      }] }, options };
    });
  }

  // ------------------------------------------------ partial detections
  const MISS_SEGMENTS = [
    { key: "found", label: "found", slot: 2 },
    { key: "miss:partial", label: "partial: a piece of it", slot: 1 },
    { key: "miss:oversized", label: "oversized: a box around it", slot: 3 },
    { key: "miss:shifted", label: "shifted: overlapping", slot: 6 },
    { key: "miss:unseen", label: "nothing overlapping", slot: 7 },
  ];
  const FP_SEGMENTS = [
    { key: "fp:part_of_missed", label: "piece of a missed box", slot: 1 },
    { key: "fp:part_of_found", label: "piece of a found box", slot: 4 },
    { key: "fp:duplicate", label: "duplicate of a found box", slot: 0 },
    { key: "fp:oversized", label: "oversized", slot: 3 },
    { key: "fp:shifted", label: "shifted", slot: 6 },
    { key: "fp:background", label: "no labelled box under it", slot: 7 },
  ];

  function segmentCount(entry, key) {
    if (key === "found") { return entry.found; }
    const [side, cause] = key.split(":");
    return side === "miss" ? entry.missed[cause] : entry.false_positives[cause];
  }

  /* One horizontal bar per class, cut into the causes of its misses (side
     "miss") or of its false positives (side "fp"), as shares of the row so a
     rare class reads on the same scale as a common one. `onPick(key, row)`
     gets the segment's group and the class row. */
  function causeBars(canvas, data, side, onPick) {
    const segments = side === "miss" ? MISS_SEGMENTS : FP_SEGMENTS;
    const rows = data.per_class.filter(row => segments.some(s => segmentCount(row, s.key) > 0));
    const totals = rows.map(row => segments.reduce((sum, s) => sum + segmentCount(row, s.key), 0));
    mount(canvas, t => {
      const datasets = segments.map(s => ({
        label: s.label, key: s.key,
        data: rows.map((row, i) => (totals[i] ? segmentCount(row, s.key) / totals[i] : 0)),
        counts: rows.map(row => segmentCount(row, s.key)),
        backgroundColor: alpha(t.series[s.slot], 0.88), borderColor: t.surface, borderWidth: 1,
        barPercentage: 0.62, categoryPercentage: 0.9,
      }));
      const options = base(t, true);
      options.indexAxis = "y";
      options.interaction = { mode: "nearest", axis: "y", intersect: true };
      options.scales = {
        x: Object.assign(rateAxis(t, side === "miss" ? "share of labelled boxes" : "share of false positives"),
          { stacked: true, ticks: Object.assign(axis(t).ticks, { callback: v => percent(v) }) }),
        y: axis(t, { stacked: true, grid: { display: false }, ticks: { color: t.text, font: { size: 12 } } }),
      };
      options.scales.x.afterFit = undefined;
      options.plugins.tooltip.callbacks = {
        title: items => rows[items[0].dataIndex].class_name,
        label: item => " " + item.dataset.label + ": " + item.dataset.counts[item.dataIndex]
          + " (" + percent(item.raw) + ")",
        footer: () => (onPick ? "click to see them" : ""),
      };
      pickable(options, (_event, elements) => {
        if (!elements.length) { return; }
        const element = elements[0];
        onPick(datasets[element.datasetIndex].key, rows[element.index],
          datasets[element.datasetIndex].label);
      }, (_event, elements) => elements.length > 0);
      return {
        type: "bar",
        data: { labels: rows.map((row, i) => row.class_name + "  (" + totals[i] + ")"), datasets },
        options,
      };
    });
    canvas.parentNode.style.height = Math.max(130, 70 + rows.length * 34) + "px";
  }

  const DETECTION_SEGMENTS = [{ key: "fp:match", label: "match", slot: 2 }].concat(FP_SEGMENTS);

  /* Every prediction above the confidence `byIou.cuts[cutStep]`, per class, by
     what it is at the match IoU `byIou.thresholds[step]`. Shares of the row,
     like causeBars; `onPick(key, row, label)` gets the segment's group and the
     class row. */
  function detectionBars(canvas, byIou, cutStep, step, onPick) {
    const count = (row, key) => row.counts[key.slice(3)][cutStep][step];
    const rows = byIou.per_class.filter(row => DETECTION_SEGMENTS.some(s => count(row, s.key) > 0));
    const totals = rows.map(row => DETECTION_SEGMENTS.reduce((sum, s) => sum + count(row, s.key), 0));
    mount(canvas, t => {
      const datasets = DETECTION_SEGMENTS.map(s => ({
        label: s.label, key: s.key,
        data: rows.map((row, i) => (totals[i] ? count(row, s.key) / totals[i] : 0)),
        counts: rows.map(row => count(row, s.key)),
        backgroundColor: alpha(t.series[s.slot], 0.88), borderColor: t.surface, borderWidth: 1,
        barPercentage: 0.62, categoryPercentage: 0.9,
      }));
      const options = base(t, true);
      options.indexAxis = "y";
      options.interaction = { mode: "nearest", axis: "y", intersect: true };
      options.scales = {
        x: Object.assign(rateAxis(t, "share of predictions"),
          { stacked: true, ticks: Object.assign(axis(t).ticks, { callback: v => percent(v) }) }),
        y: axis(t, { stacked: true, grid: { display: false }, ticks: { color: t.text, font: { size: 12 } } }),
      };
      options.scales.x.afterFit = undefined;
      options.plugins.tooltip.callbacks = {
        title: items => rows[items[0].dataIndex].class_name + " · IoU ≥ " + fixed(byIou.thresholds[step], 2)
          + " · conf ≥ " + fixed(byIou.cuts[cutStep], 2),
        label: item => " " + item.dataset.label + ": " + item.dataset.counts[item.dataIndex]
          + " (" + percent(item.raw) + ")",
        footer: () => (onPick ? "click to see their frames" : ""),
      };
      pickable(options, (_event, elements) => {
        if (!elements.length) { return; }
        const element = elements[0];
        onPick(datasets[element.datasetIndex].key, rows[element.index],
          datasets[element.datasetIndex].label);
      }, (_event, elements) => elements.length > 0);
      return {
        type: "bar",
        data: { labels: rows.map((row, i) => row.class_name + "  (" + totals[i] + ")"), datasets },
        options,
      };
    });
    canvas.parentNode.style.height = Math.max(130, 70 + rows.length * 34) + "px";
  }

  /* Predicted area over labelled area: for the boxes that were found, and for
     the pieces -- false positives sitting inside a labelled box. */
  function ratioHistogram(canvas, entry, edges) {
    mount(canvas, t => {
      const centres = edges.slice(0, -1).map((edge, i) => Math.sqrt(edge * edges[i + 1]));
      const series = [
        ["found boxes", entry.ratio.found, 0],
        ["pieces (false positives inside a box)", entry.ratio.pieces, 1],
      ];
      const datasets = series.filter(([, hist]) => hist.n).map(([label, hist, slot]) => line(
        label + "  (" + hist.n + ")", t.series[slot],
        zip(centres, hist.counts.map(c => c / hist.n)),
        { stepped: "middle", tension: 0, fill: false, n: hist.counts }));
      const options = base(t, true);
      const ratioLabel = v => (v >= 1 ? "×" + Number(v.toPrecision(2)) : "1/" + Number((1 / v).toPrecision(2)));
      options.scales = {
        x: axis(t, { type: "logarithmic", min: edges[0], max: edges[edges.length - 1],
                     title: Object.assign(titled("predicted area ÷ labelled area"), { color: t.quiet }),
                     ticks: Object.assign(axis(t).ticks, { callback: v => ratioLabel(Number(v)),
                                                           autoSkip: false, maxRotation: 0 }),
                     afterBuildTicks: scale => {
                       const ticks = [];
                       for (let v = edges[0]; v <= edges[edges.length - 1] * 1.0001; v *= 2) { ticks.push({ value: v }); }
                       scale.ticks = ticks;
                     } }),
        y: axis(t, { beginAtZero: true,
                     title: Object.assign(titled("share of each group"), { color: t.quiet }),
                     ticks: Object.assign(axis(t).ticks, { callback: v => percent(v) }),
                     afterFit(scale) { scale.width = AXIS_WIDTH; } }),
      };
      options.plugins.tgcRules.items.push({ x: 1, color: t.quiet, label: "same size" });
      if (entry.ratio.found.median !== null) {
        options.plugins.tgcRules.items.push({ x: entry.ratio.found.median, color: t.series[0], row: 1,
          label: "found median " + ratioLabel(entry.ratio.found.median) });
      }
      options.plugins.tooltip.callbacks = {
        title: items => {
          const i = items[0].dataIndex;
          return "area ratio " + ratioLabel(edges[i]) + " – " + ratioLabel(edges[i + 1]);
        },
        label: item => " " + item.dataset.label.replace(/\s+\(\d+\)$/, "") + ": "
          + item.dataset.n[item.dataIndex] + " (" + percent(item.raw.y) + ")",
      };
      return { type: "line", data: { datasets }, options };
    });
  }

  /* Along labelled box size: recall, recall if pieces counted as found, and
     the partial rate itself. */
  function partialBySize(canvas, entry, size) {
    mount(canvas, t => {
      const format = xFormatter(size);
      const points = entry.by_size.points.filter(p => p.x > 0);
      const datasets = [
        ["recall", "recall", 0], ["recall if pieces counted", "recall_with_partial", 2],
        ["partial rate", "partial", 1],
      ].map(([label, key, slot]) => line(label, t.series[slot], points.map(p => ({
        x: p.x, y: p[key].value, low: p[key].low, high: p[key].high, n: p.n, lo: p.lo, hi: p.hi,
      })), { pointRadius: entry.by_size.mode === "discrete" ? 4 : 0,
             borderDash: key === "recall_with_partial" ? [5, 4] : undefined }));
      const options = base(t, true);
      options.scales = {
        x: axis(t, { type: "logarithmic",
                     title: Object.assign(titled(size.label + (size.unit ? " — " + size.unit : "")), { color: t.quiet }),
                     ticks: Object.assign(axis(t).ticks, { callback: v => format(Number(v)),
                                                           maxTicksLimit: 30, autoSkip: false, maxRotation: 0 }),
                     afterBuildTicks: decadeTicks }),
        y: rateAxis(t, "share of labelled boxes"),
      };
      options.plugins.tooltip.callbacks = {
        title: items => {
          const raw = items[0].raw;
          return size.label + " " + format(raw.x)
            + (raw.lo !== raw.hi ? "  (bin " + format(raw.lo) + "–" + format(raw.hi) + ")" : "");
        },
        label: item => " " + item.dataset.label + ": " + fixed(item.raw.y)
          + (item.raw.low !== null ? "  (95% " + fixed(item.raw.low) + "–" + fixed(item.raw.high) + ")" : ""),
        footer: items => "n=" + items[0].raw.n,
      };
      return { type: "line", data: { datasets }, options };
    });
  }

  // ------------------------------------------------ categorical tag bars
  function wilson(hits, n) {
    if (!n) { return [null, null]; }
    const z = 1.96, p = hits / n, d = 1 + z * z / n;
    const centre = (p + z * z / (2 * n)) / d;
    const half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
    return [Math.max(0, centre - half), Math.min(1, centre + half)];
  }

  /* Which counts a metric is a proportion of, per population; null where
     the metric is not a proportion (mAP, F1) and so gets no whisker. */
  function interval(kind, metric, row) {
    if (kind === "frame") {
      if (metric === "recall") { return wilson(Math.round(row.recall * row.gt), row.gt); }
      if (metric === "precision") { return wilson(Math.round(row.precision * row.predictions), row.predictions); }
    } else if (kind === "box") {
      if (metric === "recall") { return wilson(row.found, row.gt); }
    } else if (kind === "person") {
      if (metric === "precision") { return wilson(row.hit, row.hit + row.false_alarm); }
      if (metric === "recall") { return wilson(row.hit, row.hit + row.miss); }
      if (metric === "specificity") { return wilson(row.correct_reject, row.correct_reject + row.false_alarm); }
      if (metric === "accuracy") {
        const n = row.hit + row.miss + row.false_alarm + row.correct_reject;
        return wilson(row.hit + row.correct_reject, n);
      }
    }
    return null;
  }

  /* `onPick(row)`, when given, is called with the clicked bar's row. */
  function tagBars(canvas, bar, metric, onPick) {
    const labels = Object.fromEntries(bar.metrics);
    mount(canvas, t => {
      const rows = bar.rows.filter(row => !row.empty && !(row.no_gt && metric !== "precision"));
      const values = rows.map(row => row.metrics[metric]);
      const options = base(t, false);
      options.indexAxis = "y";
      options.interaction = { mode: "nearest", axis: "y", intersect: false };
      options.scales = {
        x: rateAxis(t, labels[metric]),
        y: axis(t, { grid: { display: false }, ticks: { color: t.text, font: { size: 12 } } }),
      };
      options.scales.x.afterFit = undefined;
      const overall = bar.overall[metric];
      if (overall !== null && overall !== undefined) {
        options.plugins.tgcRules.items.push({ x: overall, color: t.text, width: 1.5, above: true,
          label: "all " + fixed(overall) });
        options.layout = { padding: { top: 16, right: 6 } };
      }
      const ranges = rows.map(row => interval(bar.kind, metric, row));
      options.plugins.tooltip.callbacks = {
        title: items => bar.label + " = " + rows[items[0].dataIndex].value,
        label: item => {
          const range = ranges[item.dataIndex];
          return " " + labels[metric] + ": " + fixed(item.raw)
            + (range && range[0] !== null ? "  (95% " + fixed(range[0]) + "–" + fixed(range[1]) + ")" : "");
        },
        footer: items => {
          const row = rows[items[0].dataIndex];
          return row.population + " " + bar.population + (row.small ? " · small slice" : "")
            + (onPick ? "\nclick to see them" : "");
        },
      };
      // A whole band picks, not just the painted bar: a short bar is as much
      // a slice as a long one.
      const bandAt = (event, chart) => {
        const index = Math.round(chart.scales.y.getValueForPixel(event.y));
        return index >= 0 && index < rows.length && event.x >= chart.chartArea.left ? rows[index] : null;
      };
      pickable(options, (event, _elements, chart) => {
        const row = bandAt(event, chart);
        if (row) { onPick(row); }
      }, (event, _elements, chart) => Boolean(bandAt(event, chart)));
      return {
        type: "bar",
        data: {
          labels: rows.map(row => row.value + "  (" + row.population + ")"),
          datasets: [{ label: labels[metric], data: values, backgroundColor: alpha(t.series[0], 0.85),
                       borderRadius: 4, barPercentage: 0.55, categoryPercentage: 0.9,
                       whiskers: ranges }],
        },
        options,
      };
    });
    const rows = bar.rows.filter(row => !row.empty).length;
    canvas.parentNode.style.height = Math.max(120, 38 + rows * 30) + "px";
  }

  // ---------------------------------------------- tag values over confidence
  function valueCurves(canvas, data, metric) {
    const labels = Object.fromEntries(data.metrics);
    mount(canvas, t => {
      const xs = data.thresholds;
      const datasets = data.series.map((series, i) =>
        line(series.value + "  (" + series.population + ")", t.series[i], zip(xs, series.lines[metric])));
      datasets.push(line("all " + data.population_label, t.quiet, zip(xs, data.overall.lines[metric]),
        { borderWidth: 1.5 }));
      const options = base(t, true);
      options.scales = {
        x: axis(t, { type: "linear", min: xs[0], max: 1,
                     title: Object.assign(titled("confidence threshold"), { color: t.quiet }) }),
        y: rateAxis(t, labels[metric]),
      };
      options.plugins.tgcRules.items.push({ x: data.score_threshold, color: t.text,
        label: "eval " + fixed(data.score_threshold, 2) });
      options.plugins.tooltip.callbacks = {
        title: items => "confidence ≥ " + fixed(items[0].raw.x, 3),
        label: item => " " + item.dataset.label + ": " + fixed(item.raw.y),
      };
      return { type: "line", data: { datasets }, options };
    });
  }

  // ------------------------------------------------- compare page (N evals)
  function compareConfidence(canvas, data, metric) {
    mount(canvas, t => {
      const datasets = [];
      data.series.slice(0, 8).forEach((series, i) => {
        datasets.push(line(series.label, t.series[i], zip(series.thresholds, series[metric])));
        datasets.push({ label: "__op " + series.label, type: "scatter",
          data: [{ x: series.score_threshold, y: series.operating[metric] }],
          pointRadius: 5, backgroundColor: t.series[i], borderColor: t.surface, borderWidth: 2 });
      });
      const options = base(t, true);
      options.scales = {
        x: axis(t, { type: "linear", min: 0, max: 1,
                     title: Object.assign(titled("confidence threshold"), { color: t.quiet }) }),
        y: rateAxis(t, metric === "f1" ? "F1" : metric),
      };
      options.plugins.tooltip.callbacks = {
        title: items => "confidence ≥ " + fixed(items[0].raw.x, 3),
        label: item => " " + item.dataset.label.replace(/^__op /, "") + ": " + fixed(item.raw.y)
          + (item.dataset.label.startsWith("__op") ? "  (its eval threshold)" : ""),
      };
      options.plugins.tooltip.filter = () => true;
      return { type: "line", data: { datasets }, options };
    });
  }

  function comparePR(canvas, data) {
    mount(canvas, t => {
      const datasets = [];
      data.series.slice(0, 8).forEach((series, i) => {
        datasets.push(line(series.label, t.series[i], zip(series.recall, series.precision),
          { tension: 0 }));
        datasets.push({ label: "__op " + series.label, type: "scatter",
          data: [{ x: series.operating.recall, y: series.operating.precision }],
          pointRadius: 5, backgroundColor: t.series[i], borderColor: t.surface, borderWidth: 2 });
      });
      const options = base(t, true);
      options.interaction = { mode: "nearest", intersect: false };
      options.scales = {
        x: axis(t, { type: "linear", min: 0, max: 1,
                     title: Object.assign(titled("recall"), { color: t.quiet }) }),
        y: rateAxis(t, "precision"),
      };
      options.plugins.tooltip.filter = () => true;
      options.plugins.tooltip.callbacks = {
        title: items => items[0].dataset.label.replace(/^__op /, ""),
        label: item => " recall " + fixed(item.raw.x) + " · precision " + fixed(item.raw.y),
      };
      return { type: "line", data: { datasets }, options };
    });
  }

  function compareMeasure(canvas, data) {
    mount(canvas, t => {
      const log = data.scale === "log";
      const format = xFormatter(data);
      const datasets = [];
      data.series.forEach((series, i) => {
        if (series.absent || i >= 8) { return; }
        const points = series.points.filter(p => p.value !== null && (!log || p.x > 0));
        datasets.push(line(series.label, t.series[i], points.map(p => ({ x: p.x, y: p.value, n: p.n,
          low: p.low, high: p.high }))));
      });
      const options = base(t, true);
      options.scales = {
        x: axis(t, { type: log ? "logarithmic" : "linear",
                     title: Object.assign(titled(data.label + (data.unit ? " — " + data.unit : "")), { color: t.quiet }),
                     ticks: Object.assign(axis(t).ticks, {
                       callback: value => format(Number(value)),
                       maxTicksLimit: log ? 30 : 8, autoSkip: !log, maxRotation: 0 }),
                     afterBuildTicks: log ? decadeTicks : undefined }),
        y: rateAxis(t, data.metric_label),
      };
      options.plugins.tooltip.callbacks = {
        title: items => data.label + " " + format(items[0].raw.x),
        label: item => " " + item.dataset.label + ": " + fixed(item.raw.y)
          + (item.raw.low !== null && item.raw.low !== undefined
            ? "  (95% " + fixed(item.raw.low) + "–" + fixed(item.raw.high) + ")" : "")
          + "  n=" + item.raw.n,
      };
      return { type: "line", data: { datasets }, options };
    });
  }

  window.TagCharts = {
    measureCurve, measureHistogram, highlight, boxShape, confidenceLines, precisionRecall,
    scoreHistogram, iouHistogram, tagBars, valueCurves, causeBars, detectionBars, ratioHistogram, partialBySize,
    compareConfidence, comparePR, compareMeasure, fixed, percent, xFormatter,
  };
})();
