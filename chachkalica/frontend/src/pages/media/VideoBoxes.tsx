import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Link, useBlocker, useParams } from "react-router"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ChevronLeft, ChevronRight, Circle, EyeOff, Maximize2, Minimize2, Pause, Play, RectangleHorizontal, Square, Trash2, Undo2 } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { useNav } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { clock, resolveColor, seriesColor } from "@/pages/videos/veaApi"
import { Kbd, Missing, typing } from "./Player"
import { PANEL, resourceRoute } from "./mediaApi"

/** `[frame, enabled, x, y, w, h, rotation]`: x/y the top-left corner, all fractions of the frame — the label-document keyframe. */
type KF = [number, boolean, number, number, number, number, number]
type Track = { id: string; label: string; keyframes: KF[]; tags?: Record<string, string> }
type Box = { x: number; y: number; w: number; h: number }

type BoxesCtx = {
  pk: number
  name: string
  negative: boolean
  exists: boolean
  can_change: boolean
  annotator: string
  fps: number
  frames: number
  width: number
  height: number
  tracks: Track[]
  done: boolean
  saved_at: string | null
  classes: string[]
  urls: { stream: string; change: string }
}

const SPEEDS = [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2]
const MIN_SIDE = 0.004
const HANDLE = 7
/** Recorded samples are thinned to the keyframes that move the box more than this (fraction of the frame). */
const THIN_TOLERANCE = 0.001
const UNDO_DEPTH = 60
const THEATRE_KEY = "video-boxes:theatre"
const MAX_ZOOM = 10

// ── keyframe maths (mirrors videos.services.video_labels.box_at) ────────────

function boxAt(track: Track, f: number, frames: number): Box | null {
  const k = track.keyframes
  if (!k.length || f < k[0][0] || (frames && f >= frames)) return null
  let lo = 0, hi = k.length - 1
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (k[mid][0] <= f) lo = mid; else hi = mid - 1 }
  const prev = k[lo]
  const exact = prev[0] === f
  if (!prev[1] && !exact) return null
  if (exact || lo === k.length - 1) return { x: prev[2], y: prev[3], w: prev[4], h: prev[5] }
  const next = k[lo + 1]
  const r = (f - prev[0]) / (next[0] - prev[0])
  const at = (i: number) => prev[i] as number + ((next[i] as number) - (prev[i] as number)) * r
  return { x: at(2), y: at(3), w: at(4), h: at(5) }
}

/** The values a keyframe at `f` would hold if the track were shown there: its box, or the last box it had. */
function lastBox(track: Track, f: number): Box | null {
  let found: KF | null = null
  for (const kf of track.keyframes) { if (kf[0] > f) break; found = kf }
  found ??= track.keyframes[0] ?? null
  return found ? { x: found[2], y: found[3], w: found[4], h: found[5] } : null
}

const kf = (f: number, enabled: boolean, b: Box): KF =>
  [f, enabled, round6(b.x), round6(b.y), round6(b.w), round6(b.h), 0]
const round6 = (v: number) => Math.round(v * 1e6) / 1e6

function putKeyframe(track: Track, point: KF): Track {
  const rest = track.keyframes.filter((k) => k[0] !== point[0])
  rest.push(point)
  rest.sort((a, b) => a[0] - b[0])
  return { ...track, keyframes: rest }
}

/** Visible stretches `[first, last]` frame of a track, the way the player shows it. */
function spans(track: Track, frames: number): [number, number][] {
  const out: [number, number][] = []
  let start: number | null = null
  for (const [f, enabled] of track.keyframes) {
    if (enabled && start == null) start = f
    else if (!enabled && start != null) { out.push([start, f]); start = null }
  }
  if (start != null) out.push([start, Math.max(start, frames - 1)])
  return out
}

/** Ramer–Douglas–Peucker over a run of enabled samples: the fewest keyframes whose interpolation stays within tolerance. */
function thinRun(run: KF[]): KF[] {
  if (run.length <= 2) return run
  const keep = new Uint8Array(run.length)
  keep[0] = 1; keep[run.length - 1] = 1
  const stack: [number, number][] = [[0, run.length - 1]]
  while (stack.length) {
    const [a, b] = stack.pop()!
    let worst = -1, idx = -1
    for (let i = a + 1; i < b; i++) {
      const r = (run[i][0] - run[a][0]) / (run[b][0] - run[a][0] || 1)
      let d = 0
      for (let j = 2; j < 6; j++) {
        const v = (run[a][j] as number) + ((run[b][j] as number) - (run[a][j] as number)) * r
        d = Math.max(d, Math.abs(v - (run[i][j] as number)))
      }
      if (d > worst) { worst = d; idx = i }
    }
    if (worst > THIN_TOLERANCE && idx > 0) { keep[idx] = 1; stack.push([a, idx], [idx, b]) }
  }
  return run.filter((_, i) => keep[i])
}

function thin(samples: KF[]): KF[] {
  const out: KF[] = []
  let run: KF[] = []
  for (const s of samples) {
    if (s[1]) { run.push(s); continue }
    out.push(...thinRun(run), s)
    run = []
  }
  out.push(...thinRun(run))
  return out
}

function clampBox(b: Box): Box {
  const w = Math.min(Math.max(b.w, MIN_SIDE), 1)
  const h = Math.min(Math.max(b.h, MIN_SIDE), 1)
  return { x: Math.min(Math.max(b.x, 0), 1 - w), y: Math.min(Math.max(b.y, 0), 1 - h), w, h }
}

let idCounter = 0
const newId = () => `b${Date.now().toString(36)}${(idCounter++).toString(36)}`

// ── page ────────────────────────────────────────────────────────────────────

/**
 * The console's own video box labeller. Boxes are tracks of keyframes, the
 * label-document format Label Studio projects sync to, so evals, overlays and
 * Tag analytics read them unchanged (`videos.services.video_boxes`).
 *
 * Paused, a drag draws or edits a box and sets a keyframe on that frame; frames
 * between keyframes interpolate. "Record play" plays at the chosen speed and
 * writes every frame it passes for the boxes being followed — the selected one,
 * and any box grabbed while it runs — so following an object with the mouse
 * labels it; the samples are thinned to keyframes when recording stops.
 */
export function VideoBoxes() {
  const { pk = "" } = useParams()
  const q = useQuery({
    queryKey: ["media-boxes", pk],
    queryFn: () => api.get<BoxesCtx>(`/api/media/videos/${pk}/boxes`),
    staleTime: Infinity,
    refetchOnWindowFocus: false,
  })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  return <Labeller key={q.data.pk} ctx={q.data} />
}

type Drag = {
  mode: "new" | "move" | "resize"
  trackId: string | null
  handle: string
  start: { x: number; y: number }
  orig: Box
  box: Box
}

type Rec = { follow: Map<string, Box>; samples: Map<string, KF[]>; ended: Set<string> }

function Labeller({ ctx }: { ctx: BoxesCtx }) {
  const { data: areas } = useNav()
  const qc = useQueryClient()
  const fps = ctx.fps || 30
  const frames = ctx.frames || 1

  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const [theatre, setTheatre] = useState(() => { try { return localStorage.getItem(THEATRE_KEY) === "1" } catch { return false } })
  const [fullscreen, setFullscreen] = useState(false)
  const [tracks, setTracksState] = useState<Track[]>(ctx.tracks)
  const tracksRef = useRef<Track[]>(ctx.tracks)
  const [selected, setSelectedState] = useState<string | null>(null)
  const selectedRef = useRef<string | null>(null)
  const [frame, setFrame] = useState(0)
  const frameRef = useRef(0)
  const [playing, setPlaying] = useState(false)
  const [recording, setRecording] = useState(false)
  const recRef = useRef<Rec | null>(null)
  const dragRef = useRef<Drag | null>(null)
  const [speed, setSpeed] = useState(0.5)
  const [classes, setClasses] = useState<string[]>(ctx.classes)
  const [cls, setCls] = useState(ctx.classes[0] ?? "")
  const clsRef = useRef(cls)
  clsRef.current = cls
  const [newClass, setNewClass] = useState("")
  const [done, setDone] = useState(ctx.done)
  const [dirty, setDirty] = useState(false)
  const [status, setStatus] = useState<{ text: string; error?: boolean } | null>(
    ctx.saved_at ? { text: `${ctx.done ? "done" : "draft"} saved ${ctx.saved_at.replace("T", " ").slice(0, 16)}` } : null)
  const undoRef = useRef<Track[][]>([])
  const [undoCount, setUndoCount] = useState(0)

  const colorOf = useMemo(() => {
    const cache = new Map<string, string>()
    return (label: string) => {
      let c = cache.get(label)
      if (!c) {
        const i = classes.indexOf(label)
        c = resolveColor(seriesColor(i >= 0 ? i : classes.length + cache.size)) || "#e5e5e5"
        cache.set(label, c)
      }
      return c
    }
  }, [classes])

  const setSelected = (id: string | null) => { selectedRef.current = id; setSelectedState(id) }
  /** Replace the tracks; `undoable` snapshots the old set first. */
  const commit = useCallback((next: Track[], undoable = true) => {
    if (undoable) {
      undoRef.current.push(tracksRef.current)
      if (undoRef.current.length > UNDO_DEPTH) undoRef.current.shift()
      setUndoCount(undoRef.current.length)
    }
    tracksRef.current = next
    setTracksState(next)
    setDirty(true)
    setStatus({ text: "unsaved changes" })
  }, [])
  const undo = useCallback(() => {
    const prev = undoRef.current.pop()
    if (!prev) return
    setUndoCount(undoRef.current.length)
    tracksRef.current = prev
    setTracksState(prev)
    setDirty(true)
    if (selectedRef.current && !prev.some((t) => t.id === selectedRef.current)) setSelected(null)
  }, [])

  // ── player size ──
  useEffect(() => { try { localStorage.setItem(THEATRE_KEY, theatre ? "1" : "0") } catch { /* private mode */ } }, [theatre])
  useEffect(() => {
    const onChange = () => setFullscreen(!!stageRef.current && document.fullscreenElement === stageRef.current)
    document.addEventListener("fullscreenchange", onChange)
    return () => document.removeEventListener("fullscreenchange", onChange)
  }, [])
  const toggleFullscreen = useCallback(() => {
    const el = stageRef.current
    if (!el) return
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {})
    else el.requestFullscreen?.().catch(() => setStatus({ text: "Fullscreen is not available here.", error: true }))
  }, [])

  // ── zoom & pan ──
  /** `z` scale, `tx`/`ty` offset in CSS px of the zoomed picture inside the viewport (transform origin top-left). */
  const viewRef = useRef({ z: 1, tx: 0, ty: 0 })
  const [zoom, setZoom] = useState(1)
  const panRef = useRef<{ x: number; y: number; tx: number; ty: number } | null>(null)
  const applyView = useCallback((next: { z: number; tx: number; ty: number }) => {
    const c = canvasRef.current, v = videoRef.current
    if (!c || !v) return
    const w = c.clientWidth, h = c.clientHeight
    const z = Math.min(MAX_ZOOM, Math.max(1, next.z))
    // Keep the viewport covered: no panning past the picture's edges.
    const tx = Math.min(0, Math.max(w - w * z, next.tx)), ty = Math.min(0, Math.max(h - h * z, next.ty))
    viewRef.current = { z, tx, ty }
    v.style.transformOrigin = "0 0"
    v.style.transform = z === 1 ? "" : `translate(${tx}px, ${ty}px) scale(${z})`
    setZoom(z)
    drawRef.current()
  }, [])
  const resetZoom = useCallback(() => applyView({ z: 1, tx: 0, ty: 0 }), [applyView])
  /** Zoom by `factor` keeping the viewport point (px, py) fixed; centre when no point is given. */
  const zoomBy = useCallback((factor: number, px?: number, py?: number) => {
    const c = canvasRef.current
    if (!c) return
    const { z, tx, ty } = viewRef.current
    const x = px ?? c.clientWidth / 2, y = py ?? c.clientHeight / 2
    const nz = Math.min(MAX_ZOOM, Math.max(1, z * factor))
    applyView({ z: nz, tx: x - ((x - tx) / z) * nz, ty: y - ((y - ty) / z) * nz })
  }, [applyView])
  useEffect(() => {
    const c = canvasRef.current
    if (!c) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const r = c.getBoundingClientRect()
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY
      zoomBy(Math.exp(-delta * 0.0015), e.clientX - r.left, e.clientY - r.top)
    }
    c.addEventListener("wheel", onWheel, { passive: false })
    return () => c.removeEventListener("wheel", onWheel)
  }, [zoomBy])
  // A new player size starts unzoomed.
  useEffect(() => { resetZoom() }, [theatre, fullscreen, resetZoom])

  // ── drawing ──
  const geometry = () => {
    const v = videoRef.current, c = canvasRef.current
    if (!v || !c) return null
    const w = c.clientWidth, h = c.clientHeight
    const vw0 = v.videoWidth || ctx.width || 16, vh0 = v.videoHeight || ctx.height || 9
    const scale = Math.min(w / vw0, h / vh0)
    const vw = vw0 * scale, vh = vh0 * scale
    const { z, tx, ty } = viewRef.current
    return { w, h, ox: tx + ((w - vw) / 2) * z, oy: ty + ((h - vh) / 2) * z, vw: vw * z, vh: vh * z }
  }

  /** The box drawn for a track on the current frame: the drag or the followed box when there is one. */
  const shownBox = (t: Track, f: number): Box | null => {
    const d = dragRef.current
    if (d && d.trackId === t.id) return d.box
    const followed = recRef.current?.follow.get(t.id)
    if (followed) return followed
    if (recRef.current?.ended.has(t.id)) return null
    return boxAt(t, f, frames)
  }

  const draw = useCallback(() => {
    const c = canvasRef.current, geo = geometry()
    if (!c || !geo) return
    const dpr = window.devicePixelRatio || 1
    if (c.width !== Math.round(geo.w * dpr)) c.width = Math.round(geo.w * dpr)
    if (c.height !== Math.round(geo.h * dpr)) c.height = Math.round(geo.h * dpr)
    const g = c.getContext("2d")
    if (!g) return
    g.setTransform(dpr, 0, 0, dpr, 0, 0)
    g.clearRect(0, 0, geo.w, geo.h)
    const f = frameRef.current
    g.font = "12px 'JetBrains Mono', monospace"
    const sel = selectedRef.current
    for (const t of tracksRef.current) {
      const b = shownBox(t, f)
      if (!b) continue
      const x0 = geo.ox + b.x * geo.vw, y0 = geo.oy + b.y * geo.vh, bw = b.w * geo.vw, bh = b.h * geo.vh
      const color = colorOf(t.label)
      const isSel = t.id === sel
      const isKey = t.keyframes.some((k) => k[0] === f)
      const followed = recRef.current?.follow.has(t.id)
      g.lineWidth = isSel ? 2.5 : 1.75
      g.strokeStyle = color
      g.setLineDash(isKey || followed ? [] : [6, 4])
      g.strokeRect(x0, y0, bw, bh)
      g.setLineDash([])
      if (isSel) {
        g.fillStyle = color
        for (const [hx, hy] of handlePoints(x0, y0, bw, bh)) g.fillRect(hx - 3.5, hy - 3.5, 7, 7)
      }
      const text = followed ? `● ${t.label}` : t.label
      const tw = g.measureText(text).width + 8
      const ly = y0 > 18 ? y0 - 18 : y0
      g.fillStyle = "rgba(0,0,0,0.72)"
      g.fillRect(x0, ly, tw, 17)
      g.fillStyle = color
      g.fillRect(x0, ly, 3, 17)
      g.fillStyle = followed ? "#ff6b6b" : "#fff"
      g.fillText(text, x0 + 6, ly + 13)
    }
    const d = dragRef.current
    if (d && d.mode === "new") {
      g.strokeStyle = colorOf(clsRef.current)
      g.lineWidth = 2
      g.setLineDash([4, 3])
      g.strokeRect(geo.ox + d.box.x * geo.vw, geo.oy + d.box.y * geo.vh, d.box.w * geo.vw, d.box.h * geo.vh)
      g.setLineDash([])
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [colorOf, frames])
  const drawRef = useRef(draw)
  drawRef.current = draw
  useEffect(() => { draw() }, [draw, tracks, selected, frame])

  /**
   * Play at `rate`. With no decoded data ahead, re-seek to the same spot first:
   * that drops a stuck download and asks the server for a fresh range. A refused
   * play() shows in the status line instead of vanishing.
   */
  const playVideo = useCallback((rate: number) => {
    const v = videoRef.current
    if (!v) return
    if (v.ended) v.currentTime = 0
    else if (v.readyState < HTMLMediaElement.HAVE_FUTURE_DATA) v.currentTime = v.currentTime
    v.playbackRate = rate
    v.play().catch((e: Error) => {
      if (e.name === "AbortError") return // superseded by a pause or seek
      setStatus({ text: `could not play: ${e.message}`, error: true })
      if (recRef.current) stopRecordingRef.current()
    })
  }, [])

  // ── recording ──
  const sample = useCallback((f: number) => {
    const rec = recRef.current
    if (!rec) return
    for (const [id, box] of rec.follow) {
      const list = rec.samples.get(id) ?? []
      const last = list[list.length - 1]
      if (last && last[0] === f) list[list.length - 1] = kf(f, true, box)
      else if (!last || last[0] < f) list.push(kf(f, true, box))
      rec.samples.set(id, list)
    }
  }, [])

  const stopRecording = useCallback(() => {
    const rec = recRef.current
    if (!rec) return
    recRef.current = null
    setRecording(false)
    videoRef.current?.pause()
    let changed = false
    let next = tracksRef.current
    for (const [id, samples] of rec.samples) {
      if (!samples.length) continue
      const f0 = samples[0][0], f1 = samples[samples.length - 1][0]
      next = next.map((t) => {
        if (t.id !== id) return t
        const kept = t.keyframes.filter((k) => k[0] < f0 || k[0] > f1)
        return { ...t, keyframes: [...kept, ...thin(samples)].sort((a, b) => a[0] - b[0]) }
      })
      changed = true
    }
    if (changed) {
      commit(next)
      const n = [...rec.samples.values()].reduce((a, s) => a + s.length, 0)
      setStatus({ text: `recorded ${n} frame${n === 1 ? "" : "s"} — unsaved` })
    }
  }, [commit])

  const startRecording = useCallback(() => {
    const v = videoRef.current
    if (!v || !ctx.can_change) return
    const f = frameRef.current
    const follow = new Map<string, Box>()
    const sel = tracksRef.current.find((t) => t.id === selectedRef.current)
    const b = sel ? boxAt(sel, f, frames) : null
    if (sel && b) follow.set(sel.id, b)
    recRef.current = { follow, samples: new Map(), ended: new Set() }
    sample(f)
    setRecording(true)
    if (!follow.size) setStatus({ text: "recording — grab a box to follow it" })
    playVideo(speed)
  }, [ctx.can_change, frames, sample, speed, playVideo])

  // ── frame clock ──
  useEffect(() => {
    const v = videoRef.current
    if (!v) return
    let handle = 0
    const onFrame = (f: number) => {
      f = Math.max(0, Math.min(frames - 1, f))
      frameRef.current = f
      setFrame((p) => (p === f ? p : f))
      if (recRef.current) sample(f)
      drawRef.current()
    }
    const fromTime = (t: number) => Math.floor(t * fps + 1e-3)
    const rvfc = typeof v.requestVideoFrameCallback === "function"
    // Re-armed in `finally`: one throw in a frame must not stop the clock for good
    // (the picture would play on while the frame, the boxes and the recording froze).
    const tick = (_n: number, meta: VideoFrameCallbackMetadata) => {
      try { onFrame(fromTime(meta.mediaTime)) } finally { handle = v.requestVideoFrameCallback(tick) }
    }
    let raf = 0
    const loop = () => { try { if (!v.paused) onFrame(fromTime(v.currentTime)) } finally { raf = requestAnimationFrame(loop) } }
    if (rvfc) handle = v.requestVideoFrameCallback(tick)
    else raf = requestAnimationFrame(loop)
    const plain = () => onFrame(fromTime(v.currentTime))
    const onPlay = () => setPlaying(true)
    const onPause = () => { setPlaying(false); plain() }
    const onEnded = () => { setPlaying(false); if (recRef.current) stopRecordingRef.current() }
    // A stalled download used to look like a dead Play button; say so instead.
    const onWaiting = () => { if (!v.paused) setStatus({ text: "buffering… (video data is not arriving)" }) }
    const onPlaying = () => setStatus((s) => (s?.text.startsWith("buffering") ? null : s))
    const onError = () => setStatus({ text: `video error: ${v.error?.message || v.error?.code || "unknown"}`, error: true })
    v.addEventListener("waiting", onWaiting)
    v.addEventListener("playing", onPlaying)
    v.addEventListener("error", onError)
    v.addEventListener("seeked", plain)
    v.addEventListener("loadeddata", plain)
    v.addEventListener("play", onPlay)
    v.addEventListener("pause", onPause)
    v.addEventListener("ended", onEnded)
    const ro = new ResizeObserver(() => applyViewRef.current(viewRef.current))
    ro.observe(v)
    return () => {
      if (rvfc) v.cancelVideoFrameCallback(handle)
      cancelAnimationFrame(raf)
      v.removeEventListener("seeked", plain)
      v.removeEventListener("loadeddata", plain)
      v.removeEventListener("play", onPlay)
      v.removeEventListener("pause", onPause)
      v.removeEventListener("ended", onEnded)
      v.removeEventListener("waiting", onWaiting)
      v.removeEventListener("playing", onPlaying)
      v.removeEventListener("error", onError)
      ro.disconnect()
    }
  }, [fps, frames, sample])
  const applyViewRef = useRef(applyView)
  applyViewRef.current = applyView
  const stopRecordingRef = useRef(stopRecording)
  stopRecordingRef.current = stopRecording

  useEffect(() => { const v = videoRef.current; if (v) v.playbackRate = speed }, [speed])

  const seek = useCallback((f: number) => {
    const v = videoRef.current
    if (!v) return
    const t = Math.max(0, Math.min(frames - 1, Math.round(f)))
    v.currentTime = (t + 0.5) / fps
    frameRef.current = t
    setFrame(t)
  }, [fps, frames])
  const step = useCallback((n: number) => {
    const v = videoRef.current
    if (!v) return
    if (recRef.current) return
    if (!v.paused) v.pause()
    seek(frameRef.current + n)
  }, [seek])
  const togglePlay = useCallback(() => {
    const v = videoRef.current
    if (!v) return
    if (recRef.current) return stopRecording()
    if (v.paused) playVideo(speed); else v.pause()
  }, [speed, stopRecording, playVideo])
  const toggleRecord = useCallback(() => {
    if (recRef.current) stopRecording()
    else { videoRef.current?.pause(); startRecording() }
  }, [startRecording, stopRecording])

  // ── track edits ──
  const toggleHidden = useCallback(() => {
    const id = selectedRef.current
    const t = tracksRef.current.find((x) => x.id === id)
    if (!t || !ctx.can_change) return
    const f = frameRef.current
    const rec = recRef.current
    if (rec?.follow.has(t.id)) {
      // Leaving the frame mid-recording: the last sample is the box, the object is gone after it.
      const box = rec.follow.get(t.id)!
      rec.follow.delete(t.id)
      rec.ended.add(t.id)
      const list = rec.samples.get(t.id) ?? []
      list.push(kf(f, false, box))
      rec.samples.set(t.id, list)
      drawRef.current()
      return
    }
    const here = t.keyframes.find((k) => k[0] === f)
    if (here && !here[1]) {
      commit(tracksRef.current.map((x) => (x.id === t.id ? putKeyframe(x, [f, true, here[2], here[3], here[4], here[5], 0]) : x)))
      return
    }
    const b = boxAt(t, f, frames)
    if (b) commit(tracksRef.current.map((x) => (x.id === t.id ? putKeyframe(x, kf(f, false, b)) : x)))
    else {
      const last = lastBox(t, f)
      if (last) commit(tracksRef.current.map((x) => (x.id === t.id ? putKeyframe(x, kf(f, true, last)) : x)))
    }
  }, [commit, ctx.can_change, frames])

  const deleteTrack = useCallback((id: string) => {
    commit(tracksRef.current.filter((t) => t.id !== id))
    if (selectedRef.current === id) setSelected(null)
  }, [commit])

  const deleteKeyframeHere = useCallback(() => {
    const id = selectedRef.current
    const t = tracksRef.current.find((x) => x.id === id)
    const f = frameRef.current
    if (!t || !t.keyframes.some((k) => k[0] === f)) return
    const left = t.keyframes.filter((k) => k[0] !== f)
    if (!left.length) return deleteTrack(t.id)
    commit(tracksRef.current.map((x) => (x.id === t.id ? { ...x, keyframes: left } : x)))
  }, [commit, deleteTrack])

  const relabel = (id: string, label: string) =>
    commit(tracksRef.current.map((t) => (t.id === id ? { ...t, label } : t)))

  // ── pointer ──
  const toFrac = (e: React.PointerEvent) => {
    const geo = geometry()!
    const r = canvasRef.current!.getBoundingClientRect()
    return { x: (e.clientX - r.left - geo.ox) / geo.vw, y: (e.clientY - r.top - geo.oy) / geo.vh, geo }
  }

  const hitTest = (px: number, py: number) => {
    const geo = geometry()
    if (!geo) return null
    const f = frameRef.current
    const sel = tracksRef.current.find((t) => t.id === selectedRef.current)
    if (sel) {
      const b = shownBox(sel, f)
      if (b) {
        const x0 = geo.ox + b.x * geo.vw, y0 = geo.oy + b.y * geo.vh
        const pts = handlePoints(x0, y0, b.w * geo.vw, b.h * geo.vh)
        for (let i = 0; i < pts.length; i++) {
          if (Math.abs(px - pts[i][0]) <= HANDLE && Math.abs(py - pts[i][1]) <= HANDLE) return { track: sel, handle: HANDLES[i], box: b }
        }
      }
    }
    // Smallest box under the pointer wins, so a box inside another stays reachable.
    let best: { track: Track; handle: string; box: Box } | null = null
    for (const t of tracksRef.current) {
      const b = shownBox(t, f)
      if (!b) continue
      const x0 = geo.ox + b.x * geo.vw, y0 = geo.oy + b.y * geo.vh
      if (px >= x0 && px <= x0 + b.w * geo.vw && py >= y0 && py <= y0 + b.h * geo.vh) {
        if (!best || b.w * b.h < best.box.w * best.box.h) best = { track: t, handle: "move", box: b }
      }
    }
    return best
  }

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if ((e.button === 1 || e.button === 2) && viewRef.current.z > 1) {
      // Middle or right drag pans a zoomed picture.
      e.preventDefault()
      e.currentTarget.setPointerCapture(e.pointerId)
      panRef.current = { x: e.clientX, y: e.clientY, tx: viewRef.current.tx, ty: viewRef.current.ty }
      e.currentTarget.style.cursor = "grabbing"
      return
    }
    if (e.button !== 0 || !ctx.can_change) return
    const v = videoRef.current
    const rec = recRef.current
    if (v && !v.paused && !rec) v.pause()
    const { x, y } = toFrac(e)
    const r = canvasRef.current!.getBoundingClientRect()
    const hit = hitTest(e.clientX - r.left, e.clientY - r.top)
    e.currentTarget.setPointerCapture(e.pointerId)
    if (hit) {
      setSelected(hit.track.id)
      if (rec) { rec.follow.set(hit.track.id, hit.box); rec.ended.delete(hit.track.id) }
      dragRef.current = { mode: hit.handle === "move" ? "move" : "resize", trackId: hit.track.id, handle: hit.handle,
        start: { x, y }, orig: hit.box, box: hit.box }
    } else {
      if (rec) return // new boxes are drawn on a paused frame
      if (!clsRef.current) { setStatus({ text: "Choose or add a class first.", error: true }); return }
      setSelected(null)
      dragRef.current = { mode: "new", trackId: null, handle: "", start: { x, y }, orig: { x, y, w: 0, h: 0 }, box: { x, y, w: 0, h: 0 } }
    }
    drawRef.current()
  }

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = panRef.current
    if (p) {
      applyView({ ...viewRef.current, tx: p.tx + e.clientX - p.x, ty: p.ty + e.clientY - p.y })
      return
    }
    const d = dragRef.current
    const c = canvasRef.current
    if (!d) {
      if (!c) return
      const r = c.getBoundingClientRect()
      const hit = hitTest(e.clientX - r.left, e.clientY - r.top)
      c.style.cursor = !hit ? (recRef.current ? "default" : "crosshair") : CURSORS[hit.handle] ?? "move"
      return
    }
    const { x, y } = toFrac(e)
    const dx = x - d.start.x, dy = y - d.start.y
    if (d.mode === "new") {
      const cx = Math.min(Math.max(x, 0), 1), cy = Math.min(Math.max(y, 0), 1)
      d.box = { x: Math.min(d.start.x, cx), y: Math.min(d.start.y, cy), w: Math.abs(cx - d.start.x), h: Math.abs(cy - d.start.y) }
    } else if (d.mode === "move") {
      d.box = clampBox({ ...d.orig, x: d.orig.x + dx, y: d.orig.y + dy })
    } else {
      let { x: x0, y: y0 } = d.orig
      let x1 = d.orig.x + d.orig.w, y1 = d.orig.y + d.orig.h
      if (d.handle.includes("w")) x0 += dx
      if (d.handle.includes("e")) x1 += dx
      if (d.handle.includes("n")) y0 += dy
      if (d.handle.includes("s")) y1 += dy
      const nx0 = Math.max(0, Math.min(x0, x1)), nx1 = Math.min(1, Math.max(x0, x1))
      const ny0 = Math.max(0, Math.min(y0, y1)), ny1 = Math.min(1, Math.max(y0, y1))
      d.box = clampBox({ x: nx0, y: ny0, w: nx1 - nx0, h: ny1 - ny0 })
    }
    const rec = recRef.current
    if (rec && d.trackId && rec.follow.has(d.trackId)) {
      rec.follow.set(d.trackId, d.box)
      // The frame on screen gets where the box is while it is on screen, not where it
      // was when the frame arrived — else every sample lags the picture by a frame.
      sample(frameRef.current)
    }
    drawRef.current()
  }

  const onPointerUp = () => {
    if (panRef.current) {
      panRef.current = null
      if (canvasRef.current) canvasRef.current.style.cursor = ""
      return
    }
    const d = dragRef.current
    if (!d) return
    dragRef.current = null
    const f = frameRef.current
    if (recRef.current) {
      // Recording: the box stays where it was let go and keeps being written each frame.
      if (d.trackId) recRef.current.follow.set(d.trackId, d.box)
      drawRef.current()
      return
    }
    if (d.mode === "new") {
      if (d.box.w < MIN_SIDE || d.box.h < MIN_SIDE) { drawRef.current(); return }
      const t: Track = { id: newId(), label: clsRef.current, keyframes: [kf(f, true, clampBox(d.box))] }
      commit([...tracksRef.current, t])
      setSelected(t.id)
      return
    }
    const same = d.box.x === d.orig.x && d.box.y === d.orig.y && d.box.w === d.orig.w && d.box.h === d.orig.h
    if (same || !d.trackId) { drawRef.current(); return }
    commit(tracksRef.current.map((t) => (t.id === d.trackId ? putKeyframe(t, kf(f, true, d.box)) : t)))
  }

  // ── keys ──
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (typing(e) || e.altKey) return
      const k = e.key
      if ((e.ctrlKey || e.metaKey) && (k === "z" || k === "Z")) { undo(); e.preventDefault(); return }
      if ((e.ctrlKey || e.metaKey) && (k === "s" || k === "S")) { saveRef.current(); e.preventDefault(); return }
      if (e.ctrlKey || e.metaKey) return
      if (k === " ") togglePlay()
      else if (k === "r" || k === "R") toggleRecord()
      else if (k === ",") step(e.shiftKey ? -10 : -1)
      else if (k === ".") step(e.shiftKey ? 10 : 1)
      else if (k === "<") step(-10)
      else if (k === ">") step(10)
      else if (k === "[") setSpeed((s) => SPEEDS[Math.max(0, SPEEDS.indexOf(s) - 1)] ?? s)
      else if (k === "]") setSpeed((s) => SPEEDS[Math.min(SPEEDS.length - 1, SPEEDS.indexOf(s) + 1)] ?? s)
      else if (k === "f" || k === "F") toggleFullscreen()
      else if (k === "0") resetZoom()
      else if (k === "+" || k === "=") zoomBy(1.25)
      else if (k === "-" || k === "_") zoomBy(0.8)
      else if ((k === "t" || k === "T") && !document.fullscreenElement) setTheatre((v) => !v)
      else if (k === "h" || k === "H") toggleHidden()
      else if (k === "k" || k === "K") deleteKeyframeHere()
      else if ((k === "Delete" || k === "Backspace") && selectedRef.current && !recRef.current) deleteTrack(selectedRef.current)
      else if (k === "Escape") { setSelected(null); dragRef.current = null; drawRef.current() }
      else if (k === "Tab") {
        const ts = tracksRef.current
        if (!ts.length) return
        const i = ts.findIndex((t) => t.id === selectedRef.current)
        setSelected(ts[(i + (e.shiftKey ? ts.length - 1 : 1)) % ts.length].id)
      } else if (/^[1-9]$/.test(k) && classes[Number(k) - 1]) {
        const name = classes[Number(k) - 1]
        setCls(name)
        if (selectedRef.current && !recRef.current) relabelRef.current(selectedRef.current, name)
      } else return
      e.preventDefault()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [classes, deleteKeyframeHere, deleteTrack, resetZoom, step, toggleFullscreen, zoomBy, toggleHidden, togglePlay, toggleRecord, undo])
  const relabelRef = useRef(relabel)
  relabelRef.current = relabel

  // ── leaving / saving ──
  useEffect(() => {
    if (!dirty) return
    const h = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = "" }
    window.addEventListener("beforeunload", h)
    return () => window.removeEventListener("beforeunload", h)
  }, [dirty])
  const blocker = useBlocker(({ currentLocation, nextLocation }) => dirty && currentLocation.pathname !== nextLocation.pathname)
  useEffect(() => {
    if (blocker.state !== "blocked") return
    if (window.confirm("Leave without saving the boxes you changed?")) blocker.proceed()
    else blocker.reset()
  }, [blocker])

  const save = useMutation({
    mutationFn: (asDone: boolean) =>
      api.post<{ tracks: Track[]; done: boolean; classes: string[] }>(`/api/media/videos/${ctx.pk}/boxes`, { tracks: tracksRef.current, done: asDone }),
    onMutate: () => setStatus({ text: "saving…" }),
    onSuccess: (res) => {
      setDone(res.done)
      setDirty(false)
      setClasses(res.classes)
      const n = res.tracks.length
      const text = `saved ${n} track${n === 1 ? "" : "s"} — ${res.done ? "done: counts as ground truth (labels by " + ctx.annotator + ")" : "draft (not ground truth yet)"}`
      setStatus({ text })
      toast.success(text)
      qc.setQueryData(["media-boxes", String(ctx.pk)], { ...ctx, tracks: tracksRef.current, done: res.done, classes: res.classes })
    },
    onError: (e: Error) => setStatus({ text: e.message, error: true }),
  })
  const saveRef = useRef(() => {})
  saveRef.current = () => { if (ctx.can_change && !save.isPending && !recRef.current) save.mutate(done) }

  const addClass = () => {
    const name = newClass.trim()
    if (!name) return
    if (!classes.includes(name)) setClasses([...classes, name])
    setCls(name)
    setNewClass("")
  }

  const sel = tracks.find((t) => t.id === selected) ?? null
  const selBox = sel ? boxAt(sel, frame, frames) : null
  const keyframesTotal = tracks.reduce((a, t) => a + t.keyframes.length, 0)

  return (
    <>
      <PageHeader
        title="Label boxes"
        crumbs={[{ label: "Video", to: "/video" }, { label: "Videos", to: resourceRoute(areas, "videos.video", "video") }, { label: ctx.name, to: resourceRoute(areas, "videos.video", "video", ctx.pk) }, { label: "Label boxes" }]}
        meta={
          <>
            <span className="text-graphite-200">{ctx.name}</span>
            <span className="num">{ctx.width}×{ctx.height} · {fps.toFixed(2)} fps · {frames} frames</span>
            <span>labels by <span className="text-graphite-200">{ctx.annotator}</span></span>
            {done ? <span className="text-state-ok">done</span> : <span className="text-state-warn">draft</span>}
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><Link to={`/play/video/${ctx.pk}`}>Player</Link></Button>
            <Button size="sm" variant="outline" disabled={!ctx.can_change || save.isPending || recording} onClick={() => save.mutate(false)}>Save draft</Button>
          </>
        }
      />

      <div className={cn("flex flex-col gap-3", !theatre && "max-w-[1280px]")}>
        {ctx.negative && (
          <div role="note" className="rounded-md border border-state-warn/40 bg-state-warn/5 px-4 py-2.5 text-[13px] text-graphite-200">
            <strong className="text-state-warn">This clip is marked negative.</strong> Evals already treat it as "nothing to find"; boxes here contradict that.
          </div>
        )}
        {!ctx.can_change && <Missing>You may not edit this video. You can look at its boxes.</Missing>}
        {!ctx.exists && <Missing>The file for this video is not on disk.</Missing>}

        <div className={cn("grid gap-3", !theatre && "lg:grid-cols-[minmax(0,1fr)_300px]")}>
          <div ref={stageRef} className={cn("flex min-w-0 flex-col gap-2", fullscreen && "h-screen bg-black p-2")}>
            <div className={cn("relative overflow-hidden rounded-md bg-black", fullscreen && "min-h-0 flex-1", recording && "ring-2 ring-state-err")}>
              <video ref={videoRef} src={classicUrl(ctx.urls.stream)} preload="auto" playsInline muted aria-label={`Video ${ctx.name}`}
                className={cn("block w-full object-contain", fullscreen ? "h-full" : theatre ? "max-h-[84vh]" : "max-h-[68vh]")} />
              <canvas ref={canvasRef} aria-label="Box editor" className="absolute inset-0 size-full touch-none select-none"
                onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp} onLostPointerCapture={onPointerUp}
                onContextMenu={(e) => e.preventDefault()} onAuxClick={(e) => e.preventDefault()} />
              {zoom > 1 && (
                <button type="button" onClick={resetZoom} title="Reset zoom (0)"
                  className="absolute right-2 top-2 rounded-[3px] bg-black/70 px-2 py-0.5 text-[12px] font-semibold text-white hover:bg-black/90">
                  <span className="num">{zoom.toFixed(1)}×</span> <span className="text-muted-foreground">reset 0</span>
                </button>
              )}
              {recording && (
                <span className="pointer-events-none absolute left-2 top-2 rounded-[3px] bg-black/70 px-2 py-0.5 text-[12px] font-semibold text-state-err">● REC {speed}×</span>
              )}
            </div>

            <Lanes tracks={tracks} frames={frames} frame={frame} selected={selected} colorOf={colorOf}
              onSeek={(f) => { if (!recRef.current) { videoRef.current?.pause(); seek(f) } }} onSelect={setSelected} />

            <div className={cn(PANEL, "flex flex-wrap items-center gap-x-2.5 gap-y-2 px-3 py-2 text-[12.5px]")}>
              <Button variant="outline" size="icon" className="size-8" aria-label="Back 10 frames" onClick={() => step(-10)} disabled={recording}><ChevronLeft className="size-4" /><ChevronLeft className="-ml-3 size-4" /></Button>
              <Button variant="outline" size="icon" className="size-8" aria-label="Back one frame" onClick={() => step(-1)} disabled={recording}><ChevronLeft className="size-4" /></Button>
              <Button variant="outline" size="sm" onClick={togglePlay}>{playing && !recording ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}{playing && !recording ? "Pause" : "Play"} <Kbd>Space</Kbd></Button>
              <Button size="sm" variant={recording ? "destructive" : "outline"} onClick={toggleRecord} disabled={!ctx.can_change}
                title="Play at the chosen speed and write the followed boxes onto every frame passed">
                {recording ? <Square className="size-3.5" /> : <Circle className="size-3.5 fill-state-err text-state-err" />}{recording ? "Stop" : "Record play"} <Kbd>R</Kbd>
              </Button>
              <Button variant="outline" size="icon" className="size-8" aria-label="Forward one frame" onClick={() => step(1)} disabled={recording}><ChevronRight className="size-4" /></Button>
              <Button variant="outline" size="icon" className="size-8" aria-label="Forward 10 frames" onClick={() => step(10)} disabled={recording}><ChevronRight className="size-4" /><ChevronRight className="-ml-3 size-4" /></Button>
              <label className="flex items-center gap-1.5">
                <span className="text-muted-foreground">Speed</span>
                <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} className="h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12.5px]">
                  {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
                </select>
              </label>
              <span className="num ml-auto text-[13px] text-foreground">
                frame {frame} <span className="text-muted-foreground">/ {frames - 1}</span>
                <span className="ml-2 text-muted-foreground">{clock(frame / fps)} / {clock(frames / fps)}</span>
              </span>
              {!fullscreen && (
                <Button variant={theatre ? "secondary" : "ghost"} size="icon" className="size-8" aria-label="Theatre mode" aria-pressed={theatre}
                  title="Theatre mode: full-width player, panels below (T)" onClick={() => setTheatre((v) => !v)}><RectangleHorizontal className="size-4" /></Button>
              )}
              <Button variant="ghost" size="icon" className="size-8" aria-label={fullscreen ? "Exit fullscreen" : "Fullscreen"}
                title={fullscreen ? "Exit fullscreen (F / Esc)" : "Fullscreen (F)"} onClick={toggleFullscreen}>
                {fullscreen ? <Minimize2 className="size-4" /> : <Maximize2 className="size-4" />}
              </Button>
            </div>
          </div>

          <div className={cn("min-w-0 gap-3", theatre ? "grid items-start md:grid-cols-3" : "flex flex-col")}>
            <div className={cn(PANEL, "flex flex-col gap-2 p-3 text-[12.5px]")}>
              <div className="label text-[11.5px] font-semibold uppercase tracking-[0.04em] text-muted-foreground">Class for new boxes</div>
              <div className="flex flex-wrap gap-1.5">
                {classes.map((c, i) => (
                  <button key={c} type="button" onClick={() => { setCls(c); if (sel && !recording) relabel(sel.id, c) }}
                    className={cn("flex items-center gap-1.5 rounded-[3px] border px-2 py-1 text-[12.5px]", c === cls ? "border-fluoro text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")}>
                    <span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: colorOf(c) }} />{c}{i < 9 && <span className="num text-[10.5px] text-muted-foreground">{i + 1}</span>}
                  </button>
                ))}
                {!classes.length && <span className="text-muted-foreground">No classes yet: add one below, or list them in videos/classes.txt or the clip's test set.</span>}
              </div>
              <div className="flex gap-1.5">
                <input value={newClass} onChange={(e) => setNewClass(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") addClass() }}
                  placeholder="add a class" aria-label="New class name" className="h-7 min-w-0 flex-1 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12.5px]" />
                <Button variant="outline" size="sm" className="h-7" onClick={addClass}>Add</Button>
              </div>
            </div>

            <div className={cn(PANEL, "flex min-h-0 flex-col text-[12.5px]")}>
              <div className="flex items-center justify-between border-b border-graphite-800 px-3 py-2">
                <span className="label text-[11.5px] font-semibold uppercase tracking-[0.04em] text-muted-foreground">Tracks · {tracks.length}</span>
                <span className="flex items-center gap-1">
                  <span className="num text-[11px] text-muted-foreground">{keyframesTotal} keyframes</span>
                  <Button variant="ghost" size="icon" className="size-7" aria-label="Undo" title="Undo (Ctrl+Z)" disabled={!undoCount} onClick={undo}><Undo2 className="size-3.5" /></Button>
                </span>
              </div>
              <ul className="max-h-[38vh] overflow-y-auto">
                {!tracks.length && <li className="px-3 py-4 text-muted-foreground">No boxes yet. Pause on a frame and drag on the picture to draw one.</li>}
                {tracks.map((t, i) => {
                  const visible = !!boxAt(t, frame, frames)
                  const sp = spans(t, frames)
                  const names = classes.includes(t.label) ? classes : [...classes, t.label]
                  return (
                    <li key={t.id} className={cn("flex items-center gap-2 border-b border-graphite-850 px-3 py-1.5 last:border-0", t.id === selected && "bg-graphite-850")}>
                      <span aria-hidden className="size-2.5 shrink-0 rounded-[2px]" style={{ background: colorOf(t.label) }} />
                      <button type="button" className="num w-6 shrink-0 text-left text-graphite-200 hover:text-foreground" onClick={() => {
                        setSelected(t.id)
                        if (!visible && sp.length && !recRef.current) { videoRef.current?.pause(); seek(sp[0][0]) }
                      }}>#{i + 1}</button>
                      <select value={t.label} disabled={!ctx.can_change || recording} onChange={(e) => relabel(t.id, e.target.value)} aria-label={`Class of track ${i + 1}`}
                        className="h-7 min-w-0 flex-1 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1 text-[12.5px]">
                        {names.map((n) => <option key={n} value={n}>{n}</option>)}
                      </select>
                      <span className="num shrink-0 text-[11px] text-muted-foreground" title="keyframes · visible on this frame">{t.keyframes.length}{visible ? " ·●" : " ·○"}</span>
                      <Button variant="ghost" size="icon" className="size-7 shrink-0 hover:text-state-err" aria-label={`Delete track ${i + 1}`} disabled={!ctx.can_change || recording}
                        onClick={() => deleteTrack(t.id)}><Trash2 className="size-3.5" /></Button>
                    </li>
                  )
                })}
              </ul>
              {sel && (
                <div className="flex flex-wrap items-center gap-1.5 border-t border-graphite-800 px-3 py-2">
                  <Button variant="outline" size="sm" className="h-7" disabled={!ctx.can_change} onClick={toggleHidden}>
                    <EyeOff className="size-3.5" />{selBox ? "Gone from here" : "Back from here"} <Kbd>H</Kbd>
                  </Button>
                  <Button variant="outline" size="sm" className="h-7" disabled={!ctx.can_change || recording || !sel.keyframes.some((k) => k[0] === frame)} onClick={deleteKeyframeHere}>
                    Drop keyframe <Kbd>K</Kbd>
                  </Button>
                </div>
              )}
            </div>

            <div className={cn(PANEL, "flex flex-col gap-2 p-3 text-[12.5px]")}>
              <label className="flex items-start gap-2">
                <input type="checkbox" checked={done} disabled={!ctx.can_change} onChange={(e) => { setDone(e.target.checked); setDirty(true); setStatus({ text: "unsaved changes" }) }} className="mt-0.5 accent-[var(--fluoro)]" />
                <span>Every object in this clip is boxed. <span className="text-muted-foreground">Only done clips count as ground truth in video evals.</span></span>
              </label>
              <Button size="sm" disabled={!ctx.can_change || save.isPending || recording} onClick={() => saveRef.current()}>Save <Kbd>Ctrl S</Kbd></Button>
              <Button size="sm" variant="outline" disabled={!ctx.can_change || save.isPending || recording} onClick={() => { setDone(true); save.mutate(true) }}>Save as done (ground truth)</Button>
              {status && <span role="status" className={cn("text-[12px]", status.error ? "text-state-err" : dirty ? "text-state-warn" : "text-muted-foreground")}>{status.text}</span>}
            </div>
          </div>
        </div>

        <details className="max-w-[100ch] text-[12.5px] leading-relaxed text-muted-foreground" open>
          <summary className="cursor-pointer text-graphite-200">How it works</summary>
          <ul className="mt-1.5 list-disc space-y-1 pl-5">
            <li><strong className="text-graphite-200">Draw:</strong> pause on a frame, pick a class (<Kbd>1</Kbd>–<Kbd>9</Kbd>) and drag on the picture. A box holds its place until its next keyframe; between keyframes it slides linearly (dashed = interpolated, solid = keyframe).</li>
            <li><strong className="text-graphite-200">Adjust:</strong> paused, drag a box or its handles: that sets a keyframe on this frame. <Kbd>,</Kbd> / <Kbd>.</Kbd> step one frame, <Kbd>Shift</Kbd> for 10.</li>
            <li><strong className="text-graphite-200">Record play</strong> (<Kbd>R</Kbd>): plays at the chosen speed (<Kbd>[</Kbd> / <Kbd>]</Kbd>) and writes the selected box onto every frame it passes; grab it (or any other box) and follow the object. A box you let go of stays put and keeps being written. Stop with <Kbd>R</Kbd> or <Kbd>Space</Kbd>; the frames are thinned to keyframes.</li>
            <li><strong className="text-graphite-200">Object leaves:</strong> <Kbd>H</Kbd> on the selected box ends it after this frame (works while recording); <Kbd>H</Kbd> where it is hidden brings it back.</li>
            <li><Kbd>Tab</Kbd> cycles boxes, <Kbd>Del</Kbd> deletes the selected track, <Kbd>K</Kbd> drops its keyframe here, <Kbd>Ctrl Z</Kbd> undoes, <Kbd>Ctrl S</Kbd> saves. <Kbd>T</Kbd> toggles theatre mode (full-width player), <Kbd>F</Kbd> fullscreen.</li>
            <li><strong className="text-graphite-200">Zoom:</strong> scroll up on the picture to zoom in where the pointer is, scroll down to zoom back out (or <Kbd>+</Kbd> / <Kbd>-</Kbd>). Drag with the right or middle button to pan; <Kbd>0</Kbd> resets.</li>
          </ul>
        </details>
      </div>
    </>
  )
}

const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"]
const CURSORS: Record<string, string> = {
  nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize",
  n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize", move: "move",
}
function handlePoints(x: number, y: number, w: number, h: number): [number, number][] {
  return [[x, y], [x + w / 2, y], [x + w, y], [x + w, y + h / 2], [x + w, y + h], [x + w / 2, y + h], [x, y + h], [x, y + h / 2]]
}

/** One lane per track: where it is visible, its keyframes, and the playhead. Click to seek. */
function Lanes({ tracks, frames, frame, selected, colorOf, onSeek, onSelect }: {
  tracks: Track[]; frames: number; frame: number; selected: string | null
  colorOf: (label: string) => string; onSeek: (f: number) => void; onSelect: (id: string) => void
}) {
  const lanes = useMemo(() => tracks.map((t) => ({
    id: t.id,
    color: colorOf(t.label),
    spans: spans(t, frames),
    ticks: t.keyframes.map((k) => (1000 * k[0]) / frames),
  })), [tracks, frames, colorOf])
  const LANE = 12
  const height = Math.max(1, lanes.length) * LANE + 8
  const at = (e: React.MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return Math.round(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * (frames - 1))
  }
  return (
    <div role="slider" tabIndex={-1} aria-label="Track timeline" aria-valuemin={0} aria-valuemax={frames - 1} aria-valuenow={frame}
      className="relative cursor-pointer rounded-[3px] border border-graphite-800 bg-graphite-950"
      style={{ height }}
      onClick={(e) => {
        onSeek(at(e))
        const lane = Math.floor((e.clientY - e.currentTarget.getBoundingClientRect().top - 4) / LANE)
        if (lanes[lane]) onSelect(lanes[lane].id)
      }}>
      <svg viewBox={`0 0 1000 ${height}`} preserveAspectRatio="none" className="absolute inset-0 size-full">
        {lanes.map((l, i) => {
          const y = 4 + i * LANE
          return (
            <g key={l.id} opacity={selected && selected !== l.id ? 0.55 : 1}>
              {l.spans.map(([a, b], j) => (
                <rect key={j} x={(1000 * a) / frames} y={y + 2} height={LANE - 4} width={Math.max(1.5, (1000 * (b - a + 1)) / frames)} fill={l.color} opacity={0.45} />
              ))}
              <path d={l.ticks.map((x) => `M${x} ${y + 1}V${y + LANE - 1}`).join("")} stroke={l.color} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
            </g>
          )
        })}
        <line x1={(1000 * frame) / frames} x2={(1000 * frame) / frames} y1={0} y2={height} stroke="var(--foreground)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
      </svg>
    </div>
  )
}
