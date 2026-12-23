/* VLM label review: one card per frame, the VLM's proposals listed by confidence.
 *
 * Each proposal is a choice between the annotator's value ("keep"), the VLM's
 * ("vlm"), or the reviewer's own ({custom: value}, entered in an editor that
 * fits the proposal: a class, or an answer in the tag's widget). Every pick is saved on the server as it is clicked (as is the
 * frame's "review additionally" flag), so a review survives a reload or a
 * restart and can be picked up by anyone. Applying a frame posts its
 * VLM-picked proposal ids, which are written back to the labels; applying with
 * nothing picked still marks it reviewed. The writes go into the run's own
 * output label set; the reviewed labels are never changed.
 *
 * Boxes are drawn client-side over the plain image so the drawing can follow
 * the picks: a removed box goes dashed, a relabel shows its new class, and a
 * picked new box turns solid.
 */
(function () {
  "use strict";

  const CONFIG = JSON.parse(document.getElementById("vcr-config").textContent);
  const CSRF = document.getElementById("vcr-csrf").value;
  // Same palette, same order, as vlm/services/label_render.py.
  const PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
    "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9a6324",
    "#800000", "#aaffc3", "#808000", "#000075", "#ff8c00", "#00c853"];
  const SVG = "http://www.w3.org/2000/svg";

  const framesEl = document.getElementById("vcr-frames");
  const moreEl = document.getElementById("vcr-more");
  const showEl = document.getElementById("vcr-show");
  const sortEl = document.getElementById("vcr-sort");
  const minEl = document.getElementById("vcr-min");
  const minLabel = document.getElementById("vcr-min-v");

  const CHOICES = {};   // frame pk -> {proposal id: "vlm" | "keep"}
  const SAVING = {};    // frame pk -> the last save's promise, so saves stay in order
  const savedEl = document.getElementById("vcr-saved");
  let FRAMES = [];
  let lastTotal = null;
  let pollTimer = null;

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, v));
    return node;
  }

  function color(className) {
    const index = CONFIG.classes.indexOf(className);
    return PALETTE[(index < 0 ? 0 : index) % PALETTE.length];
  }

  const TAGS = {};
  (CONFIG.tagSpecs || []).forEach(spec => { TAGS[spec.name] = spec; });
  const CLASS_KINDS = ["relabel", "remove", "new_box"];

  function isCustom(pick) { return !!pick && typeof pick === "object" && "custom" in pick; }
  function taken(pick) { return !!pick && pick !== "keep"; }

  // What the Custom editor starts from: the VLM's value (a removal starts from
  // the box's own class -- a custom answer to "remove" is "make it this class").
  function customDefault(item) {
    if (item.kind === "remove") return item.from;
    if (item.kind === "new_box") return item.class;
    return item.to === undefined ? null : item.to;
  }

  function minConfidence() { return Number(minEl.value) / 100; }

  function fmtValue(value) {
    if (value === null || value === undefined || value === "") return "—";
    if (Array.isArray(value)) return value.length ? value.join(", ") : "—";
    return String(value);
  }

  function pct(confidence) {
    return confidence === null || confidence === undefined ? "?" : Math.round(confidence * 100) + "%";
  }

  function confClass(confidence) {
    if (confidence === null || confidence === undefined) return "conf";
    return "conf " + (confidence >= 0.75 ? "hi" : confidence >= 0.5 ? "mid" : "lo");
  }

  function choicesFor(frame) {
    if (!CHOICES[frame.pk]) {
      const picks = {};
      const saved = frame.choices || {};
      // An applied frame shows what was accepted; an open one, the picks so far.
      (frame.proposals.items || []).forEach(item => {
        picks[item.id] = frame.status === "applied"
          ? ((frame.applied || []).includes(item.id) ? "vlm" : "keep")
          : (saved[item.id] || "keep");
      });
      CHOICES[frame.pk] = picks;
    }
    return CHOICES[frame.pk];
  }

  function setSaved(text, failed) {
    savedEl.textContent = text;
    savedEl.classList.toggle("status-error", !!failed);
  }

  // Each save sends the frame's whole state, chained per frame so a slow
  // earlier save can never land after (and overwrite) a later one.
  function save(frame, body) {
    setSaved("saving…");
    const previous = SAVING[frame.pk] || Promise.resolve();
    const next = previous.catch(() => {}).then(() => fetch(`${CONFIG.saveUrl}?run=${CONFIG.run}`, {
      method: "POST", credentials: "same-origin",
      headers: {"Content-Type": "application/json", "X-CSRFToken": CSRF},
      body: JSON.stringify(Object.assign({frame: frame.pk}, body)),
    })).then(r => r.json().then(data => {
      if (!r.ok || data.error) throw new Error(data.error || r.status);
      frame.choices = data.choices;
      frame.flagged = data.flagged;
      setSaved("all choices saved");
      return data;
    })).catch(err => {
      setSaved("NOT saved: " + err.message + " — reload before continuing", true);
      throw err;
    });
    SAVING[frame.pk] = next;
    return next;
  }

  function saveChoices(frame) {
    return save(frame, {choices: Object.assign({}, choicesFor(frame))}).catch(() => {});
  }

  // ------------------------------------------------------------- describing
  function describe(item) {
    const what = el("span", "what");
    const add = (cls, text) => what.appendChild(el("span", cls, text));
    const change = (from, to) => {
      add("from", fmtValue(from)); add("", " → "); add("to", fmtValue(to));
    };
    switch (item.kind) {
      case "relabel":
        add("k", `Box ${item.box} · class: `); change(item.from, item.to); break;
      case "remove":
        add("k", `Box ${item.box} (${item.from}) · `); add("to", "remove box"); break;
      case "box_tag":
        add("k", `Box ${item.box} · ${item.tag}: `); change(item.from, item.to); break;
      case "frame_tag":
        add("k", `Frame · ${item.tag}: `); change(item.from, item.to); break;
      case "new_box": {
        add("k", `New box ${item.box} · `); add("to", item.class);
        const tags = Object.entries(item.tags || {});
        if (tags.length) add("k", " · " + tags.map(([k, v]) => `${k}: ${fmtValue(v)}`).join("; "));
        break;
      }
      default:
        add("", item.id);
    }
    return what;
  }

  // ---------------------------------------------------------------- drawing
  function draw(svg, frame, highlight) {
    const p = frame.proposals;
    const W = p.width || 1, H = p.height || 1;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("preserveAspectRatio", "none");
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const picks = choicesFor(frame);
    const items = p.items || [];

    function box(bbox, polygon, cls, caption, opts) {
      const c = color(cls);
      const common = {fill: "none", stroke: c, "stroke-width": opts.hl ? 5 : 2,
                      "vector-effect": "non-scaling-stroke"};
      if (opts.dashed) common["stroke-dasharray"] = "6 4";
      if (opts.faded) common["stroke-opacity"] = "0.45";
      let shape;
      if (polygon && polygon.length >= 6) {
        const pts = [];
        for (let i = 0; i + 1 < polygon.length; i += 2) pts.push(`${polygon[i] * W},${polygon[i + 1] * H}`);
        shape = svgEl("polygon", Object.assign({points: pts.join(" ")}, common));
      } else {
        shape = svgEl("rect", Object.assign({x: bbox[0] * W, y: bbox[1] * H,
          width: bbox[2] * W, height: bbox[3] * H}, common));
      }
      svg.appendChild(shape);
      const label = svgEl("text", {x: bbox[0] * W + 3, y: Math.max(14, bbox[1] * H - 4),
        "font-size": Math.max(13, Math.round(H / 45))});
      label.textContent = caption;
      svg.appendChild(label);
    }

    (p.boxes || []).forEach((b, i) => {
      const number = i + 1;
      const removed = items.some(it => it.kind === "remove" && it.box === number && picks[it.id] === "vlm");
      // A relabel taken (VLM or custom), or a removal answered with a custom class.
      const relabel = items.find(it => it.box === number && taken(picks[it.id])
        && (it.kind === "relabel" || (it.kind === "remove" && isCustom(picks[it.id]))));
      const cls = relabel ? (isCustom(picks[relabel.id]) ? picks[relabel.id].custom : relabel.to) : b.class;
      const caption = `${number} ${cls}${relabel ? " (was " + b.class + ")" : ""}${removed ? " ✕" : ""}`;
      box(b.bbox, b.polygon, cls, caption, {dashed: removed, faded: removed, hl: highlight === number});
    });
    items.filter(it => it.kind === "new_box").forEach(it => {
      const on = taken(picks[it.id]);
      const cls = isCustom(picks[it.id]) ? picks[it.id].custom : it.class;
      box(it.bbox, null, cls, `${it.box} new ${cls}`,
          {dashed: !on, faded: !on, hl: highlight === it.box});
    });
  }

  // ---------------------------------------------------------- custom editor
  // The reviewer's own value, in the shape the proposal takes: a class for box
  // proposals, and for a tag the same kind of answer its widget gives in Label
  // Studio. Empty means "no answer" (clears the tag).
  function customEditor(item, value, disabled, onChange) {
    const wrap = el("span", "editor");
    const label = el("span", "k", "Your value: ");
    wrap.appendChild(label);
    function select(options, current, blank) {
      const node = el("select");
      if (blank) node.appendChild(new Option("— no answer —", ""));
      options.forEach(o => node.appendChild(new Option(o, o)));
      node.value = current === null || current === undefined ? "" : current;
      node.disabled = disabled;
      return node;
    }

    if (CLASS_KINDS.includes(item.kind)) {
      const node = select(CONFIG.classes, value, false);
      node.addEventListener("change", () => onChange(node.value));
      wrap.appendChild(node);
      return wrap;
    }
    const spec = TAGS[item.tag] || {widget: "text"};
    const widget = spec.widget;
    const choices = spec.choices || [];
    if (widget === "checkbox" || widget === "multiselect") {
      const picked = new Set(Array.isArray(value) ? value : []);
      choices.forEach(choice => {
        const opt = el("label", "opt");
        const box = el("input");
        box.type = "checkbox";
        box.checked = picked.has(choice);
        box.disabled = disabled;
        box.addEventListener("change", () => {
          if (box.checked) picked.add(choice); else picked.delete(choice);
          onChange(choices.filter(c => picked.has(c)));
        });
        opt.append(box, document.createTextNode(" " + choice));
        wrap.appendChild(opt);
      });
    } else if (widget === "radio" || widget === "dropdown") {
      const node = select(choices, Array.isArray(value) ? value[0] : value, true);
      node.addEventListener("change", () => onChange(node.value ? [node.value] : []));
      wrap.appendChild(node);
    } else if (widget === "rating") {
      const node = el("input");
      node.type = "number";
      node.min = 1;
      node.max = spec.max_rating || 5;
      node.step = 1;
      node.value = value === null || value === undefined ? "" : value;
      node.disabled = disabled;
      node.addEventListener("change", () => onChange(node.value === "" ? null : Number(node.value)));
      wrap.appendChild(node);
    } else {
      const node = el("input");
      node.type = "text";
      node.value = value === null || value === undefined ? "" : value;
      node.disabled = disabled;
      node.addEventListener("change", () => onChange(node.value.trim() || null));
      wrap.appendChild(node);
    }
    return wrap;
  }

  // ------------------------------------------------------------------ cards
  function card(frame) {
    const p = frame.proposals || {};
    const items = p.items || [];
    const done = frame.status !== "ok";
    const root = el("div", "frame" + (frame.status === "applied" ? " done" : "")
                         + (frame.flagged ? " flagged" : ""));
    root.dataset.pk = frame.pk;

    const stage = el("div", "stage");
    const img = el("img");
    img.loading = "lazy";
    img.alt = frame.image;
    img.src = `${CONFIG.imageUrl}?frame=${frame.pk}`;
    const svg = svgEl("svg");
    stage.append(img, svg);

    const side = el("div");
    const head = el("div", "head");
    const name = el("span", "name");
    if (frame.flagged) name.appendChild(el("span", "flag-badge", "⚑ review again"));
    name.appendChild(document.createTextNode(frame.image));
    head.append(name,
      el("span", "sub", `top ${pct(frame.top_confidence)} · ${items.length} proposal(s) · ${frame.status}`));
    side.appendChild(head);
    if (frame.error) side.appendChild(el("div", "err", frame.error));

    const list = el("ul", "items");
    const picks = items.length ? choicesFor(frame) : {};
    items.forEach(item => {
      const row = el("li", "item");
      row.dataset.confidence = item.confidence === null ? "" : item.confidence;
      row.appendChild(el("span", confClass(item.confidence), pct(item.confidence)));
      row.appendChild(describe(item));
      const seg = el("span", "seg");
      const keep = el("button", "keep", item.kind === "new_box" ? "Skip" : "Annotator");
      const vlm = el("button", "vlm", item.kind === "new_box" ? "Add" : "VLM");
      const custom = el("button", "custom", "Custom");
      [keep, vlm, custom].forEach(b => { b.type = "button"; b.disabled = done; });
      const editorSlot = el("div", "custom-edit");
      function paint() {
        const value = picks[item.id];
        keep.classList.toggle("on", !taken(value));
        vlm.classList.toggle("on", value === "vlm");
        custom.classList.toggle("on", isCustom(value));
        editorSlot.innerHTML = "";
        if (isCustom(value)) editorSlot.appendChild(customEditor(item, value.custom, done, chosen => {
          picks[item.id] = {custom: chosen};
          draw(svg, frame);
          saveChoices(frame);
        }));
      }
      function pick(value) {
        picks[item.id] = value;
        paint();
        draw(svg, frame);
        saveChoices(frame);
      }
      keep.addEventListener("click", () => pick("keep"));
      vlm.addEventListener("click", () => pick("vlm"));
      custom.addEventListener("click", () => {
        if (!isCustom(picks[item.id])) pick({custom: customDefault(item)});
      });
      seg.append(keep, vlm, custom);
      row.appendChild(seg);
      row.appendChild(editorSlot);
      paint();
      if (item.box) {
        row.addEventListener("mouseenter", () => draw(svg, frame, item.box));
        row.addEventListener("mouseleave", () => draw(svg, frame));
      }
      list.appendChild(row);
    });
    if (!items.length && frame.status === "ok") side.appendChild(el("p", "meta", "The VLM agrees with every label here."));
    side.appendChild(list);

    const foot = el("div", "foot");
    const msg = el("span", "msg");
    if (frame.status === "ok" && items.length) {
      const apply = el("button", "button default", "Apply frame");
      apply.type = "button";
      apply.addEventListener("click", () => applyFrames([frame], msg));
      foot.appendChild(apply);
    }
    // Flagging is independent of applying: a frame can be applied and still
    // need someone to fix what neither the annotator nor the VLM got right.
    const flag = el("label", "flag");
    const box = el("input");
    box.type = "checkbox";
    box.checked = !!frame.flagged;
    box.addEventListener("change", () => {
      const wanted = box.checked;
      save(frame, {flagged: wanted}).then(() => {
        const node = framesEl.querySelector(`.frame[data-pk="${frame.pk}"]`);
        if (node) node.replaceWith(card(frame));
      }).catch(() => { box.checked = !wanted; });
    });
    flag.append(box, document.createTextNode(" Review additionally"));
    flag.title = "Flag this image: neither the annotator nor the VLM has it fully right";
    foot.append(flag, msg);
    side.appendChild(foot);

    root.append(stage, side);
    if (p.width) draw(svg, frame);
    filterRows(root);
    return root;
  }

  function filterRows(scope) {
    const min = minConfidence();
    scope.querySelectorAll(".item").forEach(row => {
      const c = row.dataset.confidence === "" ? 0 : Number(row.dataset.confidence);
      row.classList.toggle("below", c < min);
    });
  }

  // ---------------------------------------------------------------- loading
  function query(offset) {
    return `${CONFIG.dataUrl}?run=${CONFIG.run}&show=${showEl.value}&sort=${sortEl.value}&offset=${offset}`;
  }

  function updateRun(run) {
    document.getElementById("vcr-status").textContent = run.status;
    const total = run.frames_total === null ? "?" : run.frames_total;
    document.getElementById("vcr-progress").textContent =
      `${run.frames_done}/${total} frames reviewed · ${run.open} with proposals to review` +
      (run.flagged ? ` · ${run.flagged} flagged` : "") +
      (run.errors_count ? ` · ${run.errors_count} error(s)` : "");
    document.getElementById("vcr-lasterror").textContent = run.last_error ? " · " + run.last_error : "";
    const cancel = document.getElementById("vcr-cancel");
    if (cancel && run.terminal) cancel.remove();
  }

  function load(offset) {
    return fetch(query(offset), {credentials: "same-origin"}).then(r => r.json()).then(data => {
      updateRun(data.run);
      if (offset === 0) {
        // The server's saved picks are the truth on a fresh load (someone
        // else may have carried on with this review meanwhile).
        FRAMES = []; framesEl.innerHTML = "";
        Object.keys(CHOICES).forEach(pk => delete CHOICES[pk]);
      }
      FRAMES = FRAMES.concat(data.frames);
      data.frames.forEach(f => framesEl.appendChild(card(f)));
      if (!FRAMES.length) framesEl.appendChild(el("div", "empty",
        data.run.terminal ? "Nothing to show here." : "Waiting for the VLM's first answers…"));
      moreEl.style.display = data.offset + data.frames.length < data.total ? "" : "none";
      lastTotal = data.total;
      schedulePoll(data.run.terminal);
    });
  }

  // While the run is going, new frames are announced rather than spliced in,
  // so the list does not shift under the operator mid-review.
  function schedulePoll(terminal) {
    clearTimeout(pollTimer);
    if (terminal) return;
    pollTimer = setTimeout(() => {
      fetch(query(0), {credentials: "same-origin"}).then(r => r.json()).then(data => {
        updateRun(data.run);
        if (!FRAMES.length || data.run.terminal && data.total !== lastTotal) return load(0);
        if (data.total !== lastTotal) {
          const progress = document.getElementById("vcr-progress");
          const refresh = el("a", "", " — new frames, refresh");
          refresh.href = "#";
          refresh.addEventListener("click", ev => { ev.preventDefault(); load(0); });
          progress.appendChild(refresh);
        }
        schedulePoll(data.run.terminal);
      }).catch(() => schedulePoll(false));
    }, 4000);
  }

  // ---------------------------------------------------------------- applying
  function applyFrames(frames, msg) {
    const payload = {frames: {}};
    frames.forEach(frame => {
      const picks = choicesFor(frame);
      payload.frames[frame.pk] = Object.assign({}, picks);
    });
    if (msg) msg.textContent = "Writing…";
    return fetch(`${CONFIG.applyUrl}?run=${CONFIG.run}`, {
      method: "POST", credentials: "same-origin",
      headers: {"Content-Type": "application/json", "X-CSRFToken": CSRF},
      body: JSON.stringify(payload),
    }).then(r => r.json()).then(data => {
      if (data.error) throw new Error(data.error);
      const failed = [];
      frames.forEach(frame => {
        const result = data.results[frame.pk] || {};
        const node = framesEl.querySelector(`.frame[data-pk="${frame.pk}"]`);
        if (result.status === "applied") {
          frame.status = "applied";
          frame.applied = result.applied;
          if (node) node.replaceWith(card(frame));
        } else {
          failed.push(`${frame.image}: ${result.error || result.status}`);
          if (node) {
            const err = el("div", "err", result.error || result.status);
            node.querySelector(".head").after(err);
          }
        }
      });
      const note = `${data.written} frame(s) written` +
        (data.output ? ` into ${data.output}` : "") +
        (failed.length ? ` · ${failed.length} failed` : "");
      if (msg) msg.textContent = note;
      return note;
    }).catch(err => {
      if (msg) msg.textContent = "Failed: " + err.message;
      throw err;
    });
  }

  // ----------------------------------------------------------------- toolbar
  function shownOpenFrames() { return FRAMES.filter(f => f.status === "ok" && (f.proposals.items || []).length); }

  function setAll(value) {
    const min = minConfidence();
    shownOpenFrames().forEach(frame => {
      const picks = choicesFor(frame);
      frame.proposals.items.forEach(item => {
        if (value === "keep" || (item.confidence || 0) >= min) picks[item.id] = value;
      });
      saveChoices(frame);
      const node = framesEl.querySelector(`.frame[data-pk="${frame.pk}"]`);
      if (node) node.replaceWith(card(frame));
    });
  }

  document.getElementById("vcr-accept-all").addEventListener("click", () => setAll("vlm"));
  document.getElementById("vcr-keep-all").addEventListener("click", () => setAll("keep"));
  document.getElementById("vcr-apply-all").addEventListener("click", ev => {
    const frames = shownOpenFrames();
    if (!frames.length) return;
    const accepted = frames.reduce((n, f) => n + Object.values(choicesFor(f)).filter(taken).length, 0);
    if (!confirm(`Write ${accepted} accepted proposal(s) across ${frames.length} frame(s)? Frames with nothing picked are just marked reviewed.`)) return;
    ev.target.disabled = true;
    applyFrames(frames, null).then(note => { alert(note); load(0); })
      .catch(err => alert("Failed: " + err.message))
      .finally(() => { ev.target.disabled = false; });
  });
  minEl.addEventListener("input", () => {
    minLabel.textContent = minEl.value + "%";
    filterRows(framesEl);
  });
  showEl.addEventListener("change", () => load(0));
  sortEl.addEventListener("change", () => load(0));
  moreEl.querySelector("button").addEventListener("click", () => load(FRAMES.length));

  load(0);
})();
