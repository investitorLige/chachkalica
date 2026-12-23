/* What sits behind a tag-analytics bin, bar or table cell: a panel of tiles.
 *
 * One panel per anchor, opened just below whatever was clicked (a chart's
 * caption, a table) so the reader can click bin after bin without losing the
 * chart. Tiles come worst first, as the server sorts them: the entries a dip
 * is made of are the ones worth looking at. A box or a person is a crop
 * outlined green (found / right) or red (missed / wrong); a frame is the
 * frame. Clicking a tile opens the whole frame with every box drawn and every
 * tag value it carries; arrow keys walk the loaded tiles.
 *
 * Payloads come from ?mode=members and ?mode=member_tags (tag_curves).
 *
 * With ``options.vlm`` the panel can also ask a VLM to judge the labels behind
 * it ("Verify through VLM": a 0-100 wrongness per frame, tiles then sorted by
 * it), and the lightbox can have a VLM rewrite one frame's label file
 * ("Re-annotate through VLM"), or put the annotator's file back. The work runs
 * on a worker; the panel polls ?mode=vlm_progress / ?mode=vlm_review.
 */
(function () {
  "use strict";

  const POPULATION = { frame: ["frame", "frames"], box: ["box", "boxes"], person: ["person", "people"],
                       prediction: ["prediction", "predictions"] };
  const ERROR_WORD = { frame: "with errors", box: "missed", person: "with a wrong call",
                       prediction: "false alarms" };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined) { node.textContent = text; }
    return node;
  }

  function plural(kind, n) { return n + " " + POPULATION[kind][n === 1 ? 0 : 1]; }

  const POLL_MS = 3000;
  const BUSY = { queued: true, running: true };

  function percent(value) { return Math.round(value * 100) + "%"; }

  // Low / middling / high wrongness, for the chip's colour.
  function level(value) { return value >= 0.6 ? "high" : value >= 0.3 ? "mid" : "low"; }

  function create(options) {
    const dataUrl = options.dataUrl;
    const imageUrl = options.imageUrl;
    const formatter = options.formatter || (() => (value => String(value)));
    let current = null;   // the open panel's state
    let lightbox = null;
    const vlm = options.vlm || null;
    const models = vlm ? vlm.models || [] : [];
    let model = null;     // the chosen VLM model's id, shared by panel and lightbox
    if (models.length) {
      try { model = Number(window.localStorage.getItem("tgm-vlm-model")) || null; } catch (e) { model = null; }
      if (!models.some(m => m.id === model)) {
        model = (models.find(m => m.grounding) || models[0]).id;
      }
    }
    const chooseModel = id => {
      model = Number(id);
      try { window.localStorage.setItem("tgm-vlm-model", String(model)); } catch (e) { /* private window */ }
      document.querySelectorAll(".tgm-vlm-model").forEach(select => { select.value = String(model); });
    };
    const modelInfo = () => models.find(m => m.id === model) || null;

    function post(action, fields) {
      const body = new URLSearchParams(Object.assign({ csrfmiddlewaretoken: vlm.csrf }, fields));
      return fetch(vlm.url.replace("ACTION", action), {
        method: "POST", body, credentials: "same-origin",
        headers: { "X-CSRFToken": vlm.csrf },
      })
        .then(response => response.json())
        .then(data => { if (data.error) { throw new Error(data.error); } return data; });
    }

    function modelSelect() {
      const select = el("select", "tgm-vlm-model");
      select.setAttribute("aria-label", "VLM model");
      models.forEach(m => {
        const option = el("option", "", m.name + (m.grounding ? "" : " (verify only)"));
        option.value = String(m.id);
        select.appendChild(option);
      });
      select.value = String(model);
      select.addEventListener("change", () => chooseModel(select.value));
      return select;
    }

    // The chip and badge a tile carries for its frame's review, rebuilt
    // whenever the review changes.
    function decorate(figure, item) {
      figure.querySelectorAll(".tgm-vlm-chip, .tgm-reann").forEach(node => node.remove());
      const review = item.review;
      figure.classList.toggle("reannotated", Boolean(review && review.reannotated));
      if (!review) { return; }
      let chip = null;
      if (BUSY[review.verify_status]) {
        chip = el("span", "tgm-vlm-chip busy", "VLM…");
      } else if (review.verify_status === "error") {
        chip = el("span", "tgm-vlm-chip error", "VLM error");
        chip.title = review.verify_error;
      } else if (review.wrongness !== null && review.wrongness !== undefined) {
        chip = el("span", "tgm-vlm-chip " + level(review.wrongness), percent(review.wrongness) + " wrong");
        chip.title = (review.verdict || "") + (review.model ? "  (" + review.model + ")" : "");
      }
      if (chip) { figure.appendChild(chip); }
      if (review.reannotated || BUSY[review.reannotate_status]) {
        const badge = el("span", "tgm-reann",
          BUSY[review.reannotate_status] ? "re-annotating…" : "\u2691 re-annotated");
        badge.title = "Labels rewritten by a VLM after this eval was scored; the eval's"
          + " numbers still reflect the annotator's labels until it is re-run.";
        figure.appendChild(badge);
      }
    }

    // Every loaded tile of one frame takes the frame's new review.
    function updateReview(state, image, review) {
      state.items.forEach((item, index) => {
        if (item.image !== image) { return; }
        item.review = review;
        if (state.figures[index]) { decorate(state.figures[index], item); }
      });
    }

    function get(params) {
      return fetch(dataUrl + "&" + new URLSearchParams(params).toString(), { credentials: "same-origin" })
        .then(response => response.json())
        .then(data => { if (data.error) { throw new Error(data.error); } return data; });
    }

    function tileSrc(kind, item, full) {
      const params = new URLSearchParams({ image: item.image });
      if (kind === "box") {
        params.set("gt_row", item.gt_row);
        params.set("state", item.found ? "found" : "missed");
      } else if (kind === "person" || (kind === "prediction" && item.box)) {
        params.set("box", item.box.join(","));
        params.set("state", item.errors ? "error" : "ok");
      }
      if (full) { params.set("full", "1"); params.delete("state"); }
      // The full frame draws the VLM's labels once there are some.
      if (item.review && item.review.reannotated) { params.set("v", item.review.version); }
      return imageUrl + "&" + params.toString();
    }

    function describe(kind, item) {
      if (kind === "box") { return item["class"] + " · " + (item.found ? "found" : "missed"); }
      if (kind === "prediction") {
        return item["class"] + " · " + (item.found ? "matched" : "false alarm") + " · conf " + item.score.toFixed(2);
      }
      if (kind === "person") {
        return item.errors ? item.missed + " missed, " + item.false_alarms + " false alarm" : "all right";
      }
      if (!item.errors) { return item.gt + " gt · all right"; }
      return item.gt + " gt · " + item.missed + " missed, " + item.false_positives + " FP";
    }

    // ----------------------------------------------------------- panel
    function close() {
      if (!current) { return; }
      clearTimeout(current.timer);
      current.panel.remove();
      if (current.onClose) { current.onClose(); }
      current = null;
    }

    function open(anchor, request) {
      close();
      const panel = el("div", "tgm-panel");
      const head = el("div", "tgm-head");
      const title = el("b", "", request.title || "");
      const count = el("span", "tgm-count", "Loading…");
      const toggle = el("label", "tgm-toggle");
      const errors = el("input");
      errors.type = "checkbox";
      toggle.append(errors, document.createTextNode(" errors only"));
      const shut = el("button", "button tgm-close", "×");
      shut.type = "button";
      shut.title = "Close";
      head.append(title, count, toggle, shut);
      const grid = el("div", "tgm-grid");
      const more = el("button", "button tgm-more", "Load more");
      more.type = "button";
      more.hidden = true;

      // ------------------------------------------------------ VLM bar
      const bar = vlm ? el("div", "tgm-vlm") : null;
      const sortToggle = el("input");
      sortToggle.type = "checkbox";
      const vlmStatus = el("span", "tgm-vlm-status");
      const verify = el("button", "button tgm-vlm-go", "Verify through VLM");
      verify.type = "button";
      if (bar) {
        if (!models.length) {
          bar.append(document.createTextNode("No VLM model is configured — "));
          const link = el("a", "", "add one under VLM \u2192 Models");
          link.href = vlm.modelsUrl;
          bar.append(link, document.createTextNode(" to verify these labels."));
        } else {
          const sortLabel = el("label", "tgm-toggle");
          sortLabel.append(sortToggle, document.createTextNode(" sort by VLM wrongness"));
          sortLabel.title = "Worst-judged frames first; frames the VLM has not seen last.";
          verify.title = "Ask the VLM how wrong the annotator's labels are on every frame"
            + " in this selection, and rank them by it.";
          bar.append(modelSelect(), verify, sortLabel, vlmStatus);
        }
      }
      panel.append(head);
      if (bar) { panel.append(bar); }
      panel.append(grid, more);
      anchor.insertAdjacentElement("afterend", panel);

      const state = current = { panel, grid, items: [], figures: [], kind: null, payload: null,
                                onClose: request.onClose, params: request.params, timer: null };

      function baseParams() {
        const params = Object.assign({}, request.params);
        if (request.threshold !== undefined && request.threshold !== null) {
          params.threshold = request.threshold;
        }
        return params;
      }

      function load(reset) {
        const params = Object.assign(baseParams(), {
          offset: reset ? 0 : state.items.length, errors: errors.checked ? "1" : "0",
        });
        if (sortToggle.checked) { params.sort = "vlm"; }
        more.disabled = true;
        return get(params).then(data => {
          if (current !== state) { return; }
          if (reset) { grid.innerHTML = ""; state.items = []; state.figures = []; }
          state.kind = data.kind;
          state.payload = data;
          const format = data.x_format !== undefined ? formatter(data) : null;
          data.items.forEach(item => {
            const index = state.items.length;
            state.items.push(item);
            const figure = el("figure", "tgm-tile" + (item.errors ? " bad" : ""));
            const img = el("img");
            img.loading = "lazy";
            img.alt = item.image;
            img.src = tileSrc(data.kind, item, false);
            img.addEventListener("error", () => { figure.classList.add("broken"); }, { once: true });
            const caption = el("figcaption");
            caption.append(el("span", "tgm-name", item.image));
            const detail = describe(data.kind, item)
              + (format && item.value !== null ? " · " + format(item.value) : "");
            caption.append(el("span", "tgm-detail", detail));
            figure.append(img, caption);
            figure.addEventListener("click", () => showLightbox(state, index));
            state.figures.push(figure);
            decorate(figure, item);
            grid.appendChild(figure);
          });
          // A selection the VLM has already judged opens ranked by it.
          if (reset && !sortToggle.checked && !state.autoSorted && bar && models.length
              && data.items.some(item => item.review && item.review.wrongness !== null
                                 && item.review.wrongness !== undefined)) {
            state.autoSorted = true;
            sortToggle.checked = true;
            load(true);
            return;
          }
          count.textContent = plural(data.kind, data.total) + " · " + data.errors + " "
            + ERROR_WORD[data.kind]
            + (errors.checked ? " · showing errors only" : "");
          if (!data.total) { grid.appendChild(el("p", "tgm-empty", "Nothing here.")); }
          more.hidden = state.items.length >= data.matching;
          more.textContent = "Load more (" + (data.matching - state.items.length) + " left)";
          more.disabled = false;
        }).catch(error => {
          if (current !== state) { return; }
          count.textContent = String(error.message || error);
        });
      }

      function poll() {
        clearTimeout(state.timer);
        get(Object.assign(baseParams(), { mode: "vlm_progress" })).then(progress => {
          if (current !== state) { return; }
          const done = progress.ok + progress.error;
          vlmStatus.textContent = progress.active
            ? "VLM checked " + done + " of " + progress.total + "\u2026"
            : "VLM checked " + done + " of " + progress.total
              + (progress.error ? " (" + progress.error + " failed)" : "");
          if (progress.active) {
            state.timer = setTimeout(poll, POLL_MS);
          } else {
            verify.disabled = false;
            sortToggle.checked = true;
            load(true);
          }
        }).catch(error => {
          if (current !== state) { return; }
          vlmStatus.textContent = String(error.message || error);
          verify.disabled = false;
        });
      }

      verify.addEventListener("click", () => {
        verify.disabled = true;
        vlmStatus.textContent = "Queuing\u2026";
        post("verify", Object.assign(baseParams(), { model: model })).then(data => {
          if (current !== state) { return; }
          vlmStatus.textContent = data.queued + " frame(s) queued"
            + (data.capped ? " (the first " + data.considered + " of " + data.images + ")" : "");
          poll();
        }).catch(error => {
          vlmStatus.textContent = String(error.message || error);
          verify.disabled = false;
        });
      });
      state.poll = poll;

      errors.addEventListener("change", () => load(true));
      sortToggle.addEventListener("change", () => load(true));
      more.addEventListener("click", () => load(false));
      shut.addEventListener("click", close);
      load(true);
      // A verify started earlier (or from another tab) is still reported.
      if (bar && models.length) {
        get(Object.assign(baseParams(), { mode: "vlm_progress" })).then(progress => {
          if (current !== state) { return; }
          if (progress.active) { verify.disabled = true; poll(); }
          else if (progress.ok || progress.error) {
            vlmStatus.textContent = "VLM checked " + (progress.ok + progress.error) + " of "
              + progress.total;
          }
        }).catch(() => {});
      }
      panel.scrollIntoView({ block: "nearest", behavior: "smooth" });
      return panel;
    }

    // -------------------------------------------------------- lightbox
    function ensureLightbox() {
      if (lightbox) { return lightbox; }
      const root = el("div", "tgm-lightbox");
      root.hidden = true;
      const frame = el("div", "tgm-frame");
      const img = el("img");
      const side = el("aside", "tgm-side");
      const name = el("h3");
      const status = el("p", "tgm-status");
      const legend = el("p", "tgm-legend");
      legend.innerHTML = '<span class="k found"></span>labelled, found '
        + '<span class="k missed"></span>labelled, missed '
        + '<span class="k pred"></span>model, matched '
        + '<span class="k fp"></span>model, false positive '
        + '<span class="k focus"></span>this entry';
      const tags = el("dl", "tgm-tags");
      const review = el("div", "tgm-review");
      const nav = el("div", "tgm-nav");
      const prev = el("button", "button", "← prev");
      const next = el("button", "button", "next →");
      const shut = el("button", "button", "close (Esc)");
      [prev, next, shut].forEach(b => { b.type = "button"; });
      nav.append(prev, next, shut);
      if (vlm) {
        legend.innerHTML += ' <span class="k vlm"></span>VLM re-annotation';
      }
      side.append(name, status, nav, legend);
      if (vlm) { side.append(review); }
      side.append(tags);
      frame.append(img);
      root.append(frame, side);
      document.body.appendChild(root);

      lightbox = { root, img, name, status, tags, review, prev, next, state: null, index: 0,
                   timer: null };
      const hide = () => { root.hidden = true; lightbox.state = null; clearTimeout(lightbox.timer); };
      shut.addEventListener("click", hide);
      root.addEventListener("click", event => { if (event.target === root) { hide(); } });
      prev.addEventListener("click", () => step(-1));
      next.addEventListener("click", () => step(1));
      document.addEventListener("keydown", event => {
        if (root.hidden) { return; }
        if (event.key === "Escape") { hide(); }
        if (event.key === "ArrowLeft") { step(-1); }
        if (event.key === "ArrowRight") { step(1); }
      });
      return lightbox;
    }

    function step(delta) {
      const box = lightbox;
      if (!box || !box.state) { return; }
      const index = box.index + delta;
      if (index < 0 || index >= box.state.items.length) { return; }
      showLightbox(box.state, index);
    }

    // The VLM's view of the frame in the lightbox, and the buttons to act on it.
    function renderReview(state, index) {
      const box = lightbox;
      const item = state.items[index];
      const info = item.review;
      const target = box.review;
      target.innerHTML = "";
      target.appendChild(el("h4", "", "VLM review"));
      if (info && BUSY[info.verify_status]) {
        target.appendChild(el("p", "tgm-quiet", "Being checked\u2026"));
      } else if (info && info.verify_status === "error") {
        target.appendChild(el("p", "tgm-error", "Check failed: " + info.verify_error));
      } else if (info && info.wrongness !== null && info.wrongness !== undefined) {
        const score = el("p", "");
        score.append(el("span", "tgm-vlm-chip inline " + level(info.wrongness),
          percent(info.wrongness) + " wrong"), document.createTextNode(" " + (info.verdict || "")));
        target.appendChild(score);
        const issues = info.issues || {};
        const parts = ["missing", "wrong", "loose"].filter(k => issues[k] !== undefined)
          .map(k => issues[k] + " " + k);
        if (parts.length || info.model) {
          target.appendChild(el("p", "tgm-quiet", parts.join(" \u00b7 ")
            + (info.model ? (parts.length ? " \u00b7 " : "") + info.model : "")));
        }
      } else {
        target.appendChild(el("p", "tgm-quiet", "Not checked yet \u2014 use \u201cVerify through VLM\u201d on the panel."));
      }

      if (info && info.reannotated) {
        target.appendChild(el("p", "tgm-reann-note", "\u2691 Re-annotated by the VLM"
          + (info.reannotated_at ? " on " + info.reannotated_at.slice(0, 16).replace("T", " ") : "")
          + ". The eval was scored against the annotator's labels, which this view"
          + " still uses for found/missed; the VLM's are drawn in magenta."));
      }
      if (info && info.reannotate_status === "error") {
        target.appendChild(el("p", "tgm-error", "Re-annotation failed: " + info.reannotate_error));
      }
      if (!models.length) {
        const none = el("p", "tgm-quiet", "No VLM model configured. ");
        const link = el("a", "", "Add one");
        link.href = vlm.modelsUrl;
        none.appendChild(link);
        target.appendChild(none);
        return;
      }
      const actions = el("div", "tgm-nav");
      const go = el("button", "button", BUSY[info && info.reannotate_status]
        ? "Re-annotating\u2026" : (info && info.reannotated ? "Re-annotate again" : "Re-annotate through VLM"));
      go.type = "button";
      const grounding = modelInfo() && modelInfo().grounding;
      go.disabled = !grounding || Boolean(info && BUSY[info.reannotate_status]);
      go.title = grounding ? "Replace this frame's label file with the VLM's own boxes"
        : "Pick a Qwen2.5-VL or Gemma 4 model: only those can answer with boxes.";
      go.addEventListener("click", () => {
        if (!window.confirm("Replace the labels of " + item.image + " with the VLM's boxes?\n\n"
            + "The annotator's file is kept and can be restored from here.")) { return; }
        go.disabled = true;
        post("reannotate", { image: item.image, model: model }).then(data => {
          updateReview(state, item.image, data.review);
          renderReview(state, index);
          watchReview(state, index);
        }).catch(error => { window.alert(String(error.message || error)); go.disabled = false; });
      });
      actions.append(modelSelect(), go);
      if (info && info.reannotated) {
        const undo = el("button", "button", "Restore annotator's labels");
        undo.type = "button";
        undo.addEventListener("click", () => {
          undo.disabled = true;
          post("revert", { image: item.image }).then(data => {
            updateReview(state, item.image, data.review);
            showLightbox(state, index);
            if (vlm.onChange) { vlm.onChange(); }
          }).catch(error => { window.alert(String(error.message || error)); undo.disabled = false; });
        });
        actions.append(undo);
      }
      target.appendChild(actions);
    }

    function watchReview(state, index) {
      const box = lightbox;
      const item = state.items[index];
      clearTimeout(box.timer);
      box.timer = setTimeout(() => {
        get({ mode: "vlm_review", image: item.image }).then(data => {
          const before = item.review;
          updateReview(state, item.image, data.review);
          const busy = data.review && BUSY[data.review.reannotate_status];
          const onScreen = box.state === state && box.index === index;
          if (busy) { if (onScreen) { watchReview(state, index); } return; }
          if (onScreen) { showLightbox(state, index); }
          if (data.review && data.review.reannotated
              && (!before || before.version !== data.review.version) && vlm.onChange) {
            vlm.onChange();
          }
        }).catch(() => { if (box.state === state) { watchReview(state, index); } });
      }, POLL_MS);
    }

    // The VLM's answer to one tag, as a list of strings, or null where it gave none.
    function vlmAnswer(answers, entry) {
      if (!answers) { return null; }
      let found;
      if (entry.scope === "frame") {
        found = (answers.frame || {})[entry.name];
      } else if (entry.scope === "box" && entry.row !== undefined) {
        found = ((answers.boxes || {})[String(entry.row)] || {})[entry.name];
      }
      if (found === undefined || found === null) { return null; }
      return (Array.isArray(found) ? found : [found]).map(String);
    }

    // Whether two answers say the same thing; null where that cannot be judged
    // (free text, which almost never matches word for word).
    function agrees(annotator, vlmValues, widget) {
      if (widget === "text" || annotator === null || vlmValues === null) { return null; }
      const a = annotator.split(", ").map(v => v.trim().toLowerCase()).filter(Boolean).sort();
      const b = vlmValues.map(v => v.trim().toLowerCase()).filter(Boolean).sort();
      return a.length === b.length && a.every((v, i) => v === b[i]);
    }

    // The frame's and its boxes' tag values, the annotator's beside the VLM's
    // own answer to the same question where it gave one. Box tags are grouped
    // per box, so a frame view shows every box the VLM answered about.
    function renderTags(box, state, item, entries) {
      const answers = vlm && item.review ? item.review.tags : null;
      const compare = Boolean(answers);
      box.tags.innerHTML = "";
      box.tags.classList.toggle("vlm", compare);
      const groups = [];
      const byKey = {};
      const group = (scope, row, cls) => {
        const key = scope + (row === undefined ? "" : ":" + row);
        if (!byKey[key]) {
          byKey[key] = { scope, row, cls, entries: [] };
          groups.push(byKey[key]);
        }
        if (cls && !byKey[key].cls) { byKey[key].cls = cls; }
        return byKey[key];
      };
      entries.forEach(entry => { group(entry.scope, entry.row, entry.class).entries.push(entry); });
      // Tags the VLM answered and the annotator left blank still get a row.
      if (compare) {
        const extra = [["frame", undefined, answers.frame || {}]];
        Object.keys(answers.boxes || {}).forEach(row => {
          const mine = state.kind === "frame" ? groups.some(g => g.scope === "box" && String(g.row) === row)
            : state.kind === "box" && row === String(item.gt_row);
          if (mine) { extra.push(["box", Number(row), answers.boxes[row]]); }
        });
        extra.forEach(([scope, row, given]) => {
          const target = group(scope, row);
          Object.keys(given).forEach(name => {
            if (!target.entries.some(entry => entry.name === name && entry.source === "annotator")) {
              target.entries.push({ tag: name, name, value: null, scope, row, source: "annotator",
                                    widget: "" });
            }
          });
        });
      }
      if (!groups.length) { box.tags.appendChild(el("dd", "tgm-quiet", "No tag values.")); return; }
      if (compare) {
        box.tags.append(el("dt", "tgm-col", ""), el("dd", "tgm-col", "annotator"),
                        el("dd", "tgm-col", "VLM"));
      }
      let mismatches = 0;
      groups.forEach(g => {
        const title = g.scope === "frame" ? "frame tags" : g.scope === "person" ? "person tags"
          : g.row === undefined ? "box tags"
          : "box " + (g.row + 1) + (g.cls ? " \u00b7 " + g.cls : "") + " tags";
        box.tags.appendChild(el("dt", "tgm-scope", title));
        g.entries.forEach(entry => {
          box.tags.appendChild(el("dt", "", entry.tag));
          box.tags.appendChild(el("dd", entry.value === null ? "tgm-blank" : "",
            entry.value === null ? "\u2014" : entry.value));
          if (!compare) { return; }
          const given = entry.source === "annotator" ? vlmAnswer(answers, entry) : null;
          const verdict = agrees(entry.value, given, entry.widget);
          const cell = el("dd", "tgm-vlm-tag" + (verdict === true ? " agree"
            : verdict === false ? " disagree" : ""),
            given === null ? "" : (verdict === true ? "\u2713 " : verdict === false ? "\u2717 " : "")
              + (given.length ? given.join(", ") : "none"));
          if (entry.source !== "annotator") { cell.title = "computed, not asked"; }
          if (verdict === false) { mismatches += 1; }
          box.tags.appendChild(cell);
        });
      });
      if (compare && mismatches) {
        box.tags.appendChild(el("dd", "tgm-quiet tgm-tag-sum",
          mismatches + " tag answer(s) differ from the annotator's"));
      }
    }

    function showLightbox(state, index) {
      const box = ensureLightbox();
      const item = state.items[index];
      box.state = state;
      box.index = index;
      box.root.hidden = false;
      box.img.src = tileSrc(state.kind, item, true);
      box.name.textContent = item.image;
      box.status.textContent = (index + 1) + " of " + state.payload.matching + " · "
        + describe(state.kind, item);
      box.prev.disabled = index === 0;
      box.next.disabled = index >= state.items.length - 1;
      if (vlm) {
        renderReview(state, index);
        if (item.review && BUSY[item.review.reannotate_status]) { watchReview(state, index); }
      }
      box.tags.innerHTML = "";
      box.tags.appendChild(el("dd", "tgm-quiet", "Loading tags…"));
      get({ mode: "member_tags", kind: state.kind, ref: item.ref }).then(data => {
        if (box.state !== state || box.index !== index) { return; }
        renderTags(box, state, item, data.tags);
      }).catch(error => {
        box.tags.innerHTML = "";
        box.tags.appendChild(el("dd", "tgm-quiet", String(error.message || error)));
      });
    }

    return { open, close };
  }

  window.TagMembers = { create };
})();
