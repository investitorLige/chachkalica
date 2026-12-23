/* "Mark incidents" — a timeline editor for one clip's VideoSegment rows.
 *
 * Everything is edited locally and saved in one POST that replaces the clip's
 * whole set (videos.admin.VideoAdmin.segments_view validates it), so a half-
 * finished edit never reaches the database and there is one place the rules
 * live. Leaving with unsaved changes asks first.
 */
(function () {
  "use strict";

  const root = document.getElementById("vsg");
  if (!root) { return; }
  const $ = (id) => document.getElementById(id);
  const player = $("player");

  let segments = JSON.parse($("vsg-segments").textContent);
  const classes = JSON.parse($("vsg-classes").textContent);
  let pendingIn = null, pendingOut = null;
  let dirty = false;

  function token(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }
  function colorFor(label) {
    const slot = classes.indexOf(label);
    return slot >= 0 && slot < 8 ? token("--tgc-series-" + (slot + 1), "#3987e5")
                                 : token("--body-quiet-color", "#888");
  }
  function clock(t) {
    if (t == null || isNaN(t)) { return "—"; }
    const m = Math.floor(t / 60);
    const s = t - m * 60;
    return m + ":" + (s < 10 ? "0" : "") + s.toFixed(1);
  }
  function esc(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }
  function duration() { return isFinite(player.duration) ? player.duration : 0; }
  function markDirty() { dirty = true; status("unsaved changes", false); }
  function status(text, error) {
    $("status").textContent = text;
    $("status").className = "status" + (error ? " error" : "");
  }

  // ------------------------------------------------------------ class
  function currentClass() {
    const value = $("cls").value;
    return value === "__other" ? $("cls-other").value.trim() : value;
  }
  $("cls").addEventListener("change", () => {
    $("cls-other").style.display = $("cls").value === "__other" ? "" : "none";
    if ($("cls").value === "__other") { $("cls-other").focus(); }
  });
  if (!classes.length) {
    $("cls").value = "__other";
    $("cls-other").style.display = "";
  }

  // --------------------------------------------------------- in / out
  function renderPending() {
    $("pending").textContent = pendingIn == null && pendingOut == null ? "—"
      : clock(pendingIn) + " → " + clock(pendingOut);
    draw();
  }
  function setIn() { pendingIn = player.currentTime; if (pendingOut != null && pendingOut <= pendingIn) { pendingOut = null; } renderPending(); }
  function setOut() { pendingOut = player.currentTime; renderPending(); }
  function add() {
    const label = currentClass();
    if (!label) { status("Choose a class first.", true); return; }
    if (pendingIn == null) { status("Press I where the incident starts.", true); return; }
    const end = pendingOut != null ? pendingOut : player.currentTime;
    if (end <= pendingIn) { status("The end must be after the start.", true); return; }
    segments.push({ label, start: round(pendingIn), end: round(end), note: "" });
    sortSegments();
    pendingIn = pendingOut = null;
    renderPending();
    renderTable();
    markDirty();
  }
  function round(t) { return Math.round(t * 1000) / 1000; }
  function sortSegments() { segments.sort((a, b) => a.start - b.start || a.end - b.end); }

  $("btn-in").addEventListener("click", setIn);
  $("btn-out").addEventListener("click", setOut);
  $("btn-add").addEventListener("click", add);

  document.addEventListener("keydown", (evt) => {
    const tag = (evt.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") { return; }
    if (evt.key === "i" || evt.key === "I") { setIn(); evt.preventDefault(); }
    else if (evt.key === "o" || evt.key === "O") { setOut(); evt.preventDefault(); }
    else if (evt.key === "Enter") { add(); evt.preventDefault(); }
    else if (evt.key === ",") { player.currentTime = Math.max(0, player.currentTime - 0.1); evt.preventDefault(); }
    else if (evt.key === ".") { player.currentTime = Math.min(duration(), player.currentTime + 0.1); evt.preventDefault(); }
    else if (evt.key === " " && evt.target !== player) {
      if (player.paused) { player.play(); } else { player.pause(); }
      evt.preventDefault();
    }
  });

  // --------------------------------------------------------- timeline
  function draw() {
    const span = duration() || Math.max(1, ...segments.map((s) => s.end));
    const x = (t) => (1000 * t / span).toFixed(2);
    const width = (a, b) => Math.max(1.5, 1000 * (b - a) / span).toFixed(2);
    const parts = segments.map((s, i) =>
      '<rect class="seg" data-i="' + i + '" x="' + x(s.start) + '" y="10" height="80" width="' +
      width(s.start, s.end) + '" fill="' + colorFor(s.label) + '"><title>' + esc(s.label) + " " +
      clock(s.start) + "–" + clock(s.end) + "</title></rect>");
    if (pendingIn != null) {
      const end = pendingOut != null ? pendingOut : player.currentTime;
      if (end > pendingIn) {
        parts.push('<rect class="pending" x="' + x(pendingIn) + '" y="0" height="100" width="' +
          width(pendingIn, end) + '"></rect>');
      }
    }
    parts.push('<line class="head" vector-effect="non-scaling-stroke" x1="' +
      x(player.currentTime) + '" x2="' + x(player.currentTime) + '" y1="0" y2="100"></line>');
    $("tl").innerHTML = parts.join("");
    $("now").textContent = clock(player.currentTime) + " / " + clock(duration());
  }
  $("timeline").addEventListener("click", (evt) => {
    const rect = $("timeline").getBoundingClientRect();
    player.currentTime = Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width)) * duration();
  });
  player.addEventListener("timeupdate", draw);
  player.addEventListener("seeked", draw);
  player.addEventListener("loadedmetadata", () => {
    $("duration").textContent = clock(duration());
    draw();
  });

  // ------------------------------------------------------------ table
  function renderTable() {
    const options = (selected) => {
      const names = classes.includes(selected) || !selected ? classes : [...classes, selected];
      return names.map((n) => '<option value="' + esc(n) + '"' + (n === selected ? " selected" : "") +
        ">" + esc(n) + "</option>").join("");
    };
    const rows = segments.map((s, i) =>
      '<tr data-i="' + i + '">' +
      '<td><span class="swatch" style="background:' + colorFor(s.label) + '"></span>' +
      '<select data-f="label">' + options(s.label) + "</select></td>" +
      '<td><input type="number" step="0.1" min="0" data-f="start" value="' + s.start + '"> ' +
      '<button type="button" class="button" data-now="start" title="set to now">⤓</button></td>' +
      '<td><input type="number" step="0.1" min="0" data-f="end" value="' + s.end + '"> ' +
      '<button type="button" class="button" data-now="end" title="set to now">⤓</button></td>' +
      "<td>" + (s.end - s.start).toFixed(1) + " s</td>" +
      '<td><input type="text" class="note" data-f="note" value="' + esc(s.note) + '"></td>' +
      '<td><button type="button" class="button" data-play>▶</button> ' +
      '<button type="button" class="button" data-del title="delete">✕</button></td></tr>').join("");
    $("segments").innerHTML =
      "<thead><tr><th>class</th><th>start (s)</th><th>end (s)</th><th>length</th><th>note</th>" +
      "<th></th></tr></thead><tbody>" +
      (rows || '<tr><td colspan="6" class="help">No incidents marked yet.</td></tr>') + "</tbody>";
    draw();
  }

  $("segments").addEventListener("change", (evt) => {
    const tr = evt.target.closest("tr[data-i]");
    const field = evt.target.dataset.f;
    if (!tr || !field) { return; }
    const segment = segments[parseInt(tr.dataset.i, 10)];
    segment[field] = field === "start" || field === "end" ? round(parseFloat(evt.target.value) || 0)
                                                          : evt.target.value;
    sortSegments();
    renderTable();
    markDirty();
  });
  $("segments").addEventListener("click", (evt) => {
    const tr = evt.target.closest("tr[data-i]");
    if (!tr) { return; }
    const i = parseInt(tr.dataset.i, 10);
    if (evt.target.closest("[data-del]")) {
      segments.splice(i, 1);
      renderTable();
      markDirty();
    } else if (evt.target.closest("[data-play]")) {
      player.currentTime = segments[i].start;
      player.play();
    } else if (evt.target.closest("[data-now]")) {
      segments[i][evt.target.closest("[data-now]").dataset.now] = round(player.currentTime);
      sortSegments();
      renderTable();
      markDirty();
    }
  });
  $("complete").addEventListener("change", markDirty);

  // ------------------------------------------------------------- save
  $("btn-save").addEventListener("click", async () => {
    status("saving…", false);
    let resp;
    try {
      resp = await fetch(location.pathname, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRFToken": root.dataset.csrf },
        body: JSON.stringify({ segments, complete: $("complete").checked }),
      });
    } catch (err) {
      status(String(err), true);
      return;
    }
    const body = await resp.json().catch(() => ({}));
    if (!resp.ok) { status(body.error || "Save failed.", true); return; }
    segments = body.segments;
    $("complete").checked = body.complete;
    dirty = false;
    renderTable();
    status("saved — " + segments.length + " incident" + (segments.length === 1 ? "" : "s") +
      (body.complete ? ", clip complete" : ", clip not marked complete yet"), false);
  });
  window.addEventListener("beforeunload", (evt) => {
    if (dirty) { evt.preventDefault(); evt.returnValue = ""; }
  });

  renderTable();
})();
