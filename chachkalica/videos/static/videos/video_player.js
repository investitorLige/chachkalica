/* Label boxes over the Videos tab player (videos.services.video_labels.overlay_sources).
 *
 * The boxes are per frame, so the overlay works out which frame is on screen:
 * from requestVideoFrameCallback's mediaTime where the browser has it (exact),
 * else from currentTime. Frame i is shown from i / fps.
 */
(function () {
  "use strict";

  const video = document.getElementById("vp-video");
  const canvas = document.getElementById("vp-overlay");
  const data = document.getElementById("vp-label-data");
  if (!video || !canvas || !data) { return; }
  const sources = JSON.parse(data.textContent);
  const COLORS = ["#e5484d", "#3e8ef7", "#30a46c", "#f5a524", "#8e4ec6", "#12a594"];
  let source = sources[0];
  let shownFrame = null;
  let mediaTime = null;

  function fps() { return source.fps || 25; }
  function frameOf(t) { return Math.max(0, Math.floor(t * fps() + 1e-3)); }
  function currentFrame() { return frameOf(mediaTime != null ? mediaTime : video.currentTime); }
  function colorFor(label) {
    const i = source.classes.indexOf(label);
    return COLORS[(i < 0 ? 0 : i) % COLORS.length];
  }

  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const frame = currentFrame();
    shownFrame = frame;
    const boxes = source.boxes[frame] || [];
    const total = source.frames ? " / " + (source.frames - 1) : "";
    document.getElementById("vp-now").textContent =
      "frame " + frame + total + " · " + (boxes.length ? boxes.length + " box" +
      (boxes.length === 1 ? "" : "es") : "no box");
    drawHead(frame);
    if (!document.getElementById("vp-show").checked || !video.videoWidth) { return; }

    // The video is letterboxed inside its element when aspect ratios differ.
    const scale = Math.min(w / video.videoWidth, h / video.videoHeight);
    const vw = video.videoWidth * scale, vh = video.videoHeight * scale;
    const ox = (w - vw) / 2, oy = (h - vh) / 2;
    ctx.font = "12px system-ui, sans-serif";
    ctx.lineWidth = 2;
    for (const [label, x, y, bw, bh, tags] of boxes) {
      const color = colorFor(label);
      const x0 = ox + x * vw, y0 = oy + y * vh;
      ctx.strokeStyle = color;
      ctx.strokeRect(x0, y0, bw * vw, bh * vh);
      const text = tags ? label + " · " + tags : label;
      const tw = ctx.measureText(text).width + 8;
      const ly = y0 > 18 ? y0 - 18 : y0;
      ctx.fillStyle = color;
      ctx.fillRect(x0, ly, tw, 17);
      ctx.fillStyle = "#fff";
      ctx.fillText(text, x0 + 4, ly + 13);
    }
  }

  // --------------------------------------------------------------- strip
  function frameCount() {
    if (source.frames) { return source.frames; }
    return isFinite(video.duration) ? Math.round(video.duration * fps()) : 1;
  }
  function drawStrip() {
    const n = frameCount();
    const parts = [];
    // Runs of consecutive labelled frames as one rect each.
    const frames = Object.keys(source.boxes).map(Number).sort((a, b) => a - b);
    let start = null, prev = null;
    for (const f of frames.concat([Infinity])) {
      if (start !== null && f !== prev + 1) {
        parts.push('<rect class="has" x="' + (1000 * start / n).toFixed(2) + '" y="0" height="10" width="' +
          Math.max(1, 1000 * (prev + 1 - start) / n).toFixed(2) + '"></rect>');
        start = null;
      }
      if (start === null) { start = f; }
      prev = f;
    }
    parts.push('<line class="head" id="vp-head" vector-effect="non-scaling-stroke" x1="0" x2="0" y1="0" y2="10"></line>');
    document.getElementById("vp-strip-svg").innerHTML = parts.join("");
  }
  function drawHead(frame) {
    const head = document.getElementById("vp-head");
    if (!head) { return; }
    const x = (1000 * frame / frameCount()).toFixed(2);
    head.setAttribute("x1", x);
    head.setAttribute("x2", x);
  }
  document.getElementById("vp-strip").addEventListener("click", (evt) => {
    const rect = evt.currentTarget.getBoundingClientRect();
    const f = Math.floor(frameCount() * (evt.clientX - rect.left) / rect.width);
    seekFrame(f);
  });

  // ------------------------------------------------------------ controls
  function seekFrame(f) {
    f = Math.max(0, Math.min(frameCount() - 1, f));
    mediaTime = null;
    // The middle of the frame, so rounding never lands on its neighbour.
    video.currentTime = (f + 0.5) / fps();
  }
  document.addEventListener("keydown", (evt) => {
    const tag = (evt.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") { return; }
    if (evt.key === "," || evt.key === ".") {
      video.pause();
      seekFrame((shownFrame ?? currentFrame()) + (evt.key === "," ? -1 : 1));
      evt.preventDefault();
    }
  });
  document.getElementById("vp-show").addEventListener("change", draw);
  document.getElementById("vp-source").addEventListener("change", (evt) => {
    source = sources[parseInt(evt.target.value, 10)];
    drawStrip();
    draw();
  });

  function tick(_now, meta) {
    mediaTime = meta && meta.mediaTime != null ? meta.mediaTime : null;
    draw();
    video.requestVideoFrameCallback(tick);
  }
  if (video.requestVideoFrameCallback) {
    video.requestVideoFrameCallback(tick);
  } else {
    video.addEventListener("timeupdate", draw);
  }
  video.addEventListener("seeked", () => { mediaTime = null; draw(); });
  video.addEventListener("loadedmetadata", () => { drawStrip(); draw(); });
  window.addEventListener("resize", draw);
  drawStrip();
})();
