/* Hover any tag's name -- a chart title, a table row, a dropdown, a driver
   in the ranking -- and it says what that tag is.

   The pages draw tag names from a dozen places, most of them rendered by
   script after load, so rather than threading a description through each
   renderer this looks the name up when the pointer arrives: an element whose
   text is a tag's name (or starts with one, as "pose = standing" does) gets a
   title. A `#tag-glossary` JSON block seeds the lookup; a page that fetches
   its data later adds to it with `TagGlossary.add`. */
(function () {
  "use strict";
  const glossary = {};
  let names = [];

  function add(map) {
    if (!map) { return; }
    Object.assign(glossary, map);
    // Longest first, so "box size on person" wins over "box size".
    names = Object.keys(glossary).sort((a, b) => b.length - a.length);
  }
  window.TagGlossary = { add };

  const seed = document.getElementById("tag-glossary");
  if (seed) {
    try { add(JSON.parse(seed.textContent)); } catch (err) { /* no glossary, no titles */ }
  }

  // Elements that hold a label. Rows, cells of numbers, paragraphs of prose
  // are left alone: their text only starts with a tag's name by accident.
  const LABELS = new Set(["H2", "H3", "H4", "H5", "TH", "TD", "STRONG", "B", "SPAN",
                          "LABEL", "DT", "SUMMARY", "A", "OPTION", "LI", "DIV"]);
  const MAX_TEXT = 80;
  // What may follow a tag's name in a longer label: " = level", " (unit)",
  // " ↓ · other", "measure: value", " not measured".
  const FOLLOW = /^[\s=:(·,↓→—–]/;

  function lookup(text) {
    text = (text || "").replace(/\s+/g, " ").trim();
    if (!text || text.length > MAX_TEXT) { return null; }
    if (Object.prototype.hasOwnProperty.call(glossary, text)) { return text; }
    const lower = text.toLowerCase();
    for (const name of names) {
      if (lower.startsWith(name.toLowerCase()) && FOLLOW.test(text.slice(name.length))) {
        return name;
      }
    }
    return null;
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  }

  function explain(el, name) {
    el.dataset.glossed = "";
    const text = glossary[name];
    if (el.hasAttribute("data-tip")) {
      // The drivers page's own tooltip: say it there instead of stacking a title on it.
      el.setAttribute("data-tip", el.getAttribute("data-tip") +
        `<br><span class="q">${esc(name)}: ${esc(text)}</span>`);
    } else {
      el.title = `${name}: ${text}`;
    }
  }

  function onSelect(select) {
    const option = select.options[select.selectedIndex];
    const name = option && lookup(option.textContent);
    if (name) { select.title = `${name}: ${glossary[name]}`; }
    else if (select.dataset.glossed !== undefined) { select.removeAttribute("title"); }
    if (name) { select.dataset.glossed = ""; }
  }

  document.addEventListener("mouseover", ev => {
    if (!names.length) { return; }
    let el = ev.target instanceof Element ? ev.target : null;
    if (el && el.tagName === "SELECT") { onSelect(el); return; }
    for (let depth = 0; el && depth < 3 && el !== document.body; depth += 1, el = el.parentElement) {
      if (el.dataset.glossed !== undefined) { return; }
      if (el.closest("svg, canvas, textarea, input, button")) { return; }
      if (!LABELS.has(el.tagName)) { continue; }
      // A title someone already wrote is the better explanation.
      if (el.getAttribute("title")) { return; }
      const name = lookup(el.textContent);
      if (name) { explain(el, name); return; }
    }
  }, true);

  document.addEventListener("change", ev => {
    if (ev.target instanceof Element && ev.target.tagName === "SELECT") { onSelect(ev.target); }
  }, true);
})();
