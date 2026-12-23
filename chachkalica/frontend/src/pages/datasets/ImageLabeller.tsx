import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useBlocker, useParams, useSearchParams } from "react-router"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { toast } from "sonner"
import { ChevronLeft, ChevronRight, SkipForward, Star, Trash2, Undo2 } from "lucide-react"
import { api } from "@/lib/api"
import { useNav } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { resolveColor, seriesColor } from "@/pages/videos/veaApi"
import { Kbd, Missing, typing } from "@/pages/media/Player"
import { PANEL, resourceRoute } from "@/pages/media/mediaApi"

type Spec = {
  scope: "frame" | "region"; name: string; widget: string; choices: string[]
  max_rating: number; required: boolean; classes: string[]
}
type Answer = string[] | number | string
type Answers = Record<string, Answer>
type LBox = { id: string; label: string; x: number; y: number; w: number; h: number; tags: Answers }
type Box = { x: number; y: number; w: number; h: number }
type State = "labelled" | "skipped" | "prediction" | "empty"
type TaskRow = { id: number; name: string; state: State; boxes: number }
type Ctx = {
  pk: number; title: string; dataset: { pk: number; name: string }; annotator: string
  can_change: boolean; classes: string[]; tags: Spec[]; tasks: TaskRow[]
}
type TaskData = Omit<TaskRow, "boxes"> & {
  source: "annotation" | "prediction" | "none"; annotation_id: number | null; updated_at: string | null
  boxes: LBox[]; frame_tags: Answers; kept: number; width: number; height: number
}
type Snapshot = { boxes: LBox[]; frame: Answers }

const MIN_SIDE = 0.002
const HANDLE = 7
const MAX_ZOOM = 12
const UNDO_DEPTH = 60
const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"]
const CURSORS: Record<string, string> = {
  nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize",
  n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize", move: "move",
}
const STATE_LABEL: Record<State, string> = { labelled: "labelled", skipped: "skipped", prediction: "pre-annotated", empty: "not labelled" }

const handlePoints = (x: number, y: number, w: number, h: number): [number, number][] =>
  [[x, y], [x + w / 2, y], [x + w, y], [x + w, y + h / 2], [x + w, y + h], [x + w / 2, y + h], [x, y + h], [x, y + h / 2]]
const clampBox = (b: Box): Box => {
  const w = Math.min(Math.max(b.w, MIN_SIDE), 1), h = Math.min(Math.max(b.h, MIN_SIDE), 1)
  return { x: Math.min(Math.max(b.x, 0), 1 - w), y: Math.min(Math.max(b.y, 0), 1 - h), w, h }
}
const ID_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
const newId = () => Array.from({ length: 10 }, () => ID_CHARS[Math.floor(Math.random() * ID_CHARS.length)]).join("")
const applies = (s: Spec, label: string) => !s.classes.length || s.classes.includes(label)
const answered = (v: Answer | undefined) => v != null && v !== "" && !(Array.isArray(v) && !v.length)
const imageUrl = (pk: number | string, name: string) => `/api/label/projects/${pk}/image?name=${encodeURIComponent(name)}`

// ── page ────────────────────────────────────────────────────────────────────

/**
 * The console's image box labeller for a dataset project — boxes, their
 * box-wide tags and the image's frame-wide tags. It reads the annotator's Label
 * Studio project and saves back into it, in the format Label Studio's own
 * editor writes, so sync, promote and Tag analytics are unchanged
 * (`fleet.services.image_labeller`). Moving to another image saves first.
 */
export function ImageLabeller() {
  const { pk = "" } = useParams()
  const q = useQuery({
    queryKey: ["label-ctx", pk],
    queryFn: () => api.get<Ctx>(`/api/label/projects/${pk}`),
    staleTime: Infinity,
    refetchOnWindowFocus: false,
  })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  return <Session ctx={q.data} />
}

function Session({ ctx }: { ctx: Ctx }) {
  const { data: areas } = useNav()
  const qc = useQueryClient()
  const [params, setParams] = useSearchParams()
  const tasks = ctx.tasks
  const wanted = Number(params.get("t"))
  let index = tasks.findIndex((t) => t.id === wanted)
  if (index < 0) {
    index = tasks.findIndex((t) => t.state !== "labelled" && t.state !== "skipped")
    if (index < 0) index = 0
  }
  const task = tasks[index]
  const [cls, setCls] = useState(ctx.classes[0] ?? "")

  const goTo = useCallback((i: number) => {
    const t = tasks[Math.max(0, Math.min(tasks.length - 1, i))]
    if (t) setParams({ t: String(t.id) }, { replace: true })
  }, [setParams, tasks])
  const nextOpen = useCallback((from: number) => {
    for (let k = 1; k <= tasks.length; k++) {
      const i = (from + k) % tasks.length
      if (tasks[i].state !== "labelled" && tasks[i].state !== "skipped") return i
    }
    return -1
  }, [tasks])

  const taskQ = useQuery({
    queryKey: ["label-task", ctx.pk, task?.id],
    queryFn: () => api.get<TaskData>(`/api/label/projects/${ctx.pk}/tasks/${task!.id}`),
    enabled: !!task,
    staleTime: Infinity,
    refetchOnWindowFocus: false,
  })

  // Warm the next image so stepping forward is instant.
  useEffect(() => {
    const next = tasks[index + 1]
    if (!next) return
    qc.prefetchQuery({
      queryKey: ["label-task", ctx.pk, next.id],
      queryFn: () => api.get<TaskData>(`/api/label/projects/${ctx.pk}/tasks/${next.id}`),
      staleTime: Infinity,
    })
    new Image().src = imageUrl(ctx.pk, next.name)
  }, [ctx.pk, index, qc, tasks])

  const onSaved = useCallback((d: TaskData) => {
    qc.setQueryData(["label-task", ctx.pk, d.id], d)
    qc.setQueryData<Ctx>(["label-ctx", String(ctx.pk)], (old) => old && {
      ...old, tasks: old.tasks.map((t) => (t.id === d.id ? { id: d.id, name: d.name, state: d.state, boxes: d.boxes.length } : t)),
    })
  }, [ctx.pk, qc])

  const counts = useMemo(() => {
    const c = { labelled: 0, skipped: 0, prediction: 0, empty: 0 }
    for (const t of tasks) c[t.state]++
    return c
  }, [tasks])

  return (
    <>
      <PageHeader
        title="Label images"
        crumbs={[
          { label: "Projects", to: resourceRoute(areas, "fleet.project", "fleet") },
          { label: ctx.title, to: resourceRoute(areas, "fleet.project", "fleet", ctx.pk) },
          { label: "Label images" },
        ]}
        meta={
          <>
            <span className="text-graphite-200">{ctx.dataset.name}</span>
            <span>annotator <span className="text-graphite-200">{ctx.annotator}</span></span>
            <span className="num"><span className="text-state-ok">{counts.labelled}</span> / {tasks.length} labelled
              {counts.skipped ? ` · ${counts.skipped} skipped` : ""}{counts.prediction ? ` · ${counts.prediction} pre-annotated` : ""}</span>
          </>
        }
      />
      {!tasks.length ? <Missing>This project has no images.</Missing> : (
        <div className="flex flex-col gap-3">
          {!ctx.can_change && <Missing>You may not edit this project. You can look at its labels.</Missing>}
          <TaskStrip tasks={tasks} index={index} onPick={goTo} />
          {taskQ.error ? <ErrorPanel message={(taskQ.error as Error).message} /> : !taskQ.data || taskQ.data.id !== task.id ? (
            <div className="h-[72vh] animate-pulse rounded-md bg-graphite-900" />
          ) : (
            <Editor key={task.id} ctx={ctx} data={taskQ.data} index={index} total={tasks.length}
              cls={cls} setCls={setCls} onSaved={onSaved} goTo={goTo} nextOpen={() => nextOpen(index)} />
          )}
        </div>
      )}
    </>
  )
}

/** Every image as a sliver coloured by its state; click to jump. */
function TaskStrip({ tasks, index, onPick }: { tasks: TaskRow[]; index: number; onPick: (i: number) => void }) {
  const n = tasks.length
  const fill: Record<State, string> = { labelled: "fill-state-ok", skipped: "fill-state-err", prediction: "fill-state-warn", empty: "fill-graphite-700" }
  return (
    <div className="flex items-center gap-3 text-[12px] text-muted-foreground">
      <div role="slider" tabIndex={-1} aria-label="Images" aria-valuemin={1} aria-valuemax={n} aria-valuenow={index + 1}
        className="relative h-4 flex-1 cursor-pointer overflow-hidden rounded-[3px] border border-graphite-800 bg-graphite-950"
        onClick={(e) => { const r = e.currentTarget.getBoundingClientRect(); onPick(Math.floor(((e.clientX - r.left) / r.width) * n)) }}>
        <svg viewBox={`0 0 ${n} 1`} preserveAspectRatio="none" className="absolute inset-0 size-full">
          {tasks.map((t, i) => <rect key={t.id} x={i} y={0} width={1.02} height={1} className={fill[t.state]} />)}
          <rect x={index} y={0} width={Math.max(1, n / 300)} height={1} fill="var(--foreground)" />
        </svg>
      </div>
      <span className="flex shrink-0 items-center gap-2.5">
        <Legend cls="bg-state-ok" text="labelled" /><Legend cls="bg-state-warn" text="pre-annotated" />
        <Legend cls="bg-graphite-700" text="not labelled" /><Legend cls="bg-state-err" text="skipped" />
      </span>
    </div>
  )
}
const Legend = ({ cls, text }: { cls: string; text: string }) =>
  <span className="flex items-center gap-1"><span aria-hidden className={cn("size-2.5 rounded-[2px]", cls)} />{text}</span>

// ── editor (one image) ──────────────────────────────────────────────────────

type Drag = { mode: "new" | "move" | "resize"; id: string | null; handle: string; start: { x: number; y: number }; orig: Box; box: Box }

function Editor({ ctx, data, index, total, cls, setCls, onSaved, goTo, nextOpen }: {
  ctx: Ctx; data: TaskData; index: number; total: number; cls: string; setCls: (c: string) => void
  onSaved: (d: TaskData) => void; goTo: (i: number) => void; nextOpen: () => number
}) {
  const imgRef = useRef<HTMLImageElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [boxes, setBoxesState] = useState<LBox[]>(data.boxes)
  const boxesRef = useRef<LBox[]>(data.boxes)
  const [frame, setFrameState] = useState<Answers>(data.frame_tags)
  const frameRef = useRef<Answers>(data.frame_tags)
  const [selected, setSelectedState] = useState<string | null>(null)
  const selectedRef = useRef<string | null>(null)
  const dragRef = useRef<Drag | null>(null)
  const clsRef = useRef(cls)
  clsRef.current = cls
  const [dirty, setDirty] = useState(false)
  const dirtyRef = useRef(false)
  const [saving, setSaving] = useState(false)
  const [status, setStatus] = useState<{ text: string; error?: boolean } | null>(null)
  const undoRef = useRef<Snapshot[]>([])
  const [undoCount, setUndoCount] = useState(0)
  const regionSpecs = useMemo(() => ctx.tags.filter((s) => s.scope === "region"), [ctx.tags])
  const frameSpecs = useMemo(() => ctx.tags.filter((s) => s.scope !== "region"), [ctx.tags])

  const colorOf = useMemo(() => {
    const cache = new Map<string, string>()
    return (label: string) => {
      let c = cache.get(label)
      if (!c) {
        const i = ctx.classes.indexOf(label)
        c = resolveColor(seriesColor(i >= 0 ? i : ctx.classes.length + cache.size)) || "#e5e5e5"
        cache.set(label, c)
      }
      return c
    }
  }, [ctx.classes])

  const missingFor = useCallback((b: LBox) =>
    regionSpecs.filter((s) => s.required && applies(s, b.label) && !answered(b.tags[s.name])).map((s) => s.name), [regionSpecs])

  const setSelected = (id: string | null) => { selectedRef.current = id; setSelectedState(id) }
  const markDirty = () => { dirtyRef.current = true; setDirty(true); setStatus({ text: "unsaved changes" }) }
  const snapshot = () => {
    undoRef.current.push({ boxes: boxesRef.current, frame: frameRef.current })
    if (undoRef.current.length > UNDO_DEPTH) undoRef.current.shift()
    setUndoCount(undoRef.current.length)
  }
  const commitBoxes = useCallback((next: LBox[]) => {
    snapshot()
    boxesRef.current = next
    setBoxesState(next)
    markDirty()
  }, [])
  const commitFrame = useCallback((next: Answers) => {
    snapshot()
    frameRef.current = next
    setFrameState(next)
    markDirty()
  }, [])
  const undo = useCallback(() => {
    const prev = undoRef.current.pop()
    if (!prev) return
    setUndoCount(undoRef.current.length)
    boxesRef.current = prev.boxes; setBoxesState(prev.boxes)
    frameRef.current = prev.frame; setFrameState(prev.frame)
    markDirty()
    if (selectedRef.current && !prev.boxes.some((b) => b.id === selectedRef.current)) setSelected(null)
  }, [])

  // ── zoom & pan ──
  const viewRef = useRef({ z: 1, tx: 0, ty: 0 })
  const [zoom, setZoom] = useState(1)
  const panRef = useRef<{ x: number; y: number; tx: number; ty: number } | null>(null)
  const applyView = useCallback((next: { z: number; tx: number; ty: number }) => {
    const c = canvasRef.current, im = imgRef.current
    if (!c || !im) return
    const w = c.clientWidth, h = c.clientHeight
    const z = Math.min(MAX_ZOOM, Math.max(1, next.z))
    const tx = Math.min(0, Math.max(w - w * z, next.tx)), ty = Math.min(0, Math.max(h - h * z, next.ty))
    viewRef.current = { z, tx, ty }
    im.style.transformOrigin = "0 0"
    im.style.transform = z === 1 ? "" : `translate(${tx}px, ${ty}px) scale(${z})`
    setZoom(z)
    drawRef.current()
  }, [])
  const resetZoom = useCallback(() => applyView({ z: 1, tx: 0, ty: 0 }), [applyView])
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
    const ro = new ResizeObserver(() => applyView(viewRef.current))
    ro.observe(c)
    return () => { c.removeEventListener("wheel", onWheel); ro.disconnect() }
  }, [applyView, zoomBy])

  // ── drawing ──
  const geometry = () => {
    const im = imgRef.current, c = canvasRef.current
    if (!im || !c) return null
    const w = c.clientWidth, h = c.clientHeight
    const iw = im.naturalWidth || data.width || 16, ih = im.naturalHeight || data.height || 9
    const scale = Math.min(w / iw, h / ih)
    const vw = iw * scale, vh = ih * scale
    const { z, tx, ty } = viewRef.current
    return { w, h, ox: tx + ((w - vw) / 2) * z, oy: ty + ((h - vh) / 2) * z, vw: vw * z, vh: vh * z }
  }
  const shownBox = (b: LBox): Box => (dragRef.current?.id === b.id ? dragRef.current.box : b)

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
    g.font = "12px 'JetBrains Mono', monospace"
    const sel = selectedRef.current
    for (const t of boxesRef.current) {
      const b = shownBox(t)
      const x0 = geo.ox + b.x * geo.vw, y0 = geo.oy + b.y * geo.vh, bw = b.w * geo.vw, bh = b.h * geo.vh
      const color = colorOf(t.label)
      const isSel = t.id === sel
      g.lineWidth = isSel ? 2.5 : 1.75
      g.strokeStyle = color
      g.strokeRect(x0, y0, bw, bh)
      if (isSel) {
        g.fillStyle = color
        for (const [hx, hy] of handlePoints(x0, y0, bw, bh)) g.fillRect(hx - 3.5, hy - 3.5, 7, 7)
      }
      const missing = missingFor(t).length > 0
      const text = missing ? `${t.label} !` : t.label
      const tw = g.measureText(text).width + 8
      const ly = y0 > 18 ? y0 - 18 : y0
      g.fillStyle = "rgba(0,0,0,0.72)"
      g.fillRect(x0, ly, tw, 17)
      g.fillStyle = color
      g.fillRect(x0, ly, 3, 17)
      g.fillStyle = missing ? "#ffb347" : "#fff"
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
  }, [colorOf, missingFor])
  const drawRef = useRef(draw)
  drawRef.current = draw
  useEffect(() => { draw() }, [draw, boxes, selected])

  // ── pointer ──
  const hitTest = (px: number, py: number) => {
    const geo = geometry()
    if (!geo) return null
    const sel = boxesRef.current.find((b) => b.id === selectedRef.current)
    if (sel) {
      const b = shownBox(sel)
      const pts = handlePoints(geo.ox + b.x * geo.vw, geo.oy + b.y * geo.vh, b.w * geo.vw, b.h * geo.vh)
      for (let i = 0; i < pts.length; i++) {
        if (Math.abs(px - pts[i][0]) <= HANDLE && Math.abs(py - pts[i][1]) <= HANDLE) return { box: sel, handle: HANDLES[i] }
      }
    }
    // Smallest box under the pointer wins, so a box inside another stays reachable.
    let best: { box: LBox; handle: string } | null = null
    for (const t of boxesRef.current) {
      const b = shownBox(t)
      const x0 = geo.ox + b.x * geo.vw, y0 = geo.oy + b.y * geo.vh
      if (px >= x0 && px <= x0 + b.w * geo.vw && py >= y0 && py <= y0 + b.h * geo.vh) {
        if (!best || b.w * b.h < best.box.w * best.box.h) best = { box: t, handle: "move" }
      }
    }
    return best
  }
  const toFrac = (e: React.PointerEvent) => {
    const geo = geometry()!
    const r = canvasRef.current!.getBoundingClientRect()
    return { x: (e.clientX - r.left - geo.ox) / geo.vw, y: (e.clientY - r.top - geo.oy) / geo.vh }
  }

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if ((e.button === 1 || e.button === 2) && viewRef.current.z > 1) {
      e.preventDefault()
      e.currentTarget.setPointerCapture(e.pointerId)
      panRef.current = { x: e.clientX, y: e.clientY, tx: viewRef.current.tx, ty: viewRef.current.ty }
      e.currentTarget.style.cursor = "grabbing"
      return
    }
    if (e.button !== 0) return
    const r = canvasRef.current!.getBoundingClientRect()
    const hit = hitTest(e.clientX - r.left, e.clientY - r.top)
    if (hit) {
      setSelected(hit.box.id)
      if (!ctx.can_change) { drawRef.current(); return }
      e.currentTarget.setPointerCapture(e.pointerId)
      const { x, y } = toFrac(e)
      const orig = { x: hit.box.x, y: hit.box.y, w: hit.box.w, h: hit.box.h }
      dragRef.current = { mode: hit.handle === "move" ? "move" : "resize", id: hit.box.id, handle: hit.handle, start: { x, y }, orig, box: orig }
    } else {
      setSelected(null)
      if (!ctx.can_change) { drawRef.current(); return }
      if (!clsRef.current) { setStatus({ text: "Choose a class first.", error: true }); return }
      e.currentTarget.setPointerCapture(e.pointerId)
      const { x, y } = toFrac(e)
      dragRef.current = { mode: "new", id: null, handle: "", start: { x, y }, orig: { x, y, w: 0, h: 0 }, box: { x, y, w: 0, h: 0 } }
    }
    drawRef.current()
  }

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = panRef.current
    if (p) { applyView({ ...viewRef.current, tx: p.tx + e.clientX - p.x, ty: p.ty + e.clientY - p.y }); return }
    const d = dragRef.current
    const c = canvasRef.current
    if (!d) {
      if (!c) return
      const r = c.getBoundingClientRect()
      const hit = hitTest(e.clientX - r.left, e.clientY - r.top)
      c.style.cursor = !hit ? (ctx.can_change ? "crosshair" : "default") : CURSORS[hit.handle] ?? "move"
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
    if (d.mode === "new") {
      if (d.box.w < MIN_SIDE || d.box.h < MIN_SIDE) { drawRef.current(); return }
      const b: LBox = { id: newId(), label: clsRef.current, ...clampBox(d.box), tags: {} }
      commitBoxes([...boxesRef.current, b])
      setSelected(b.id)
      return
    }
    const same = d.box.x === d.orig.x && d.box.y === d.orig.y && d.box.w === d.orig.w && d.box.h === d.orig.h
    if (same || !d.id) { drawRef.current(); return }
    commitBoxes(boxesRef.current.map((b) => (b.id === d.id ? { ...b, ...d.box } : b)))
  }

  // ── edits ──
  const relabel = useCallback((id: string, label: string) =>
    commitBoxes(boxesRef.current.map((b) => (b.id === id ? { ...b, label } : b))), [commitBoxes])
  const deleteBox = useCallback((id: string) => {
    commitBoxes(boxesRef.current.filter((b) => b.id !== id))
    if (selectedRef.current === id) setSelected(null)
  }, [commitBoxes])
  const setBoxTag = (id: string, name: string, value: Answer | undefined) =>
    commitBoxes(boxesRef.current.map((b) => {
      if (b.id !== id) return b
      const tags = { ...b.tags }
      if (answered(value)) tags[name] = value!
      else delete tags[name]
      return { ...b, tags }
    }))
  const setFrameTag = (name: string, value: Answer | undefined) => {
    const next = { ...frameRef.current }
    if (answered(value)) next[name] = value!
    else delete next[name]
    commitFrame(next)
  }

  // ── saving & moving on ──
  const save = useCallback(async (): Promise<boolean> => {
    if (!ctx.can_change) return true
    const firstMissing = boxesRef.current.find((b) => missingFor(b).length)
    const frameMissing = frameSpecs.filter((s) => s.required && !answered(frameRef.current[s.name])).map((s) => s.name)
    if (firstMissing || frameMissing.length) {
      if (firstMissing) setSelected(firstMissing.id)
      setStatus({
        error: true,
        text: firstMissing
          ? `Answer ${missingFor(firstMissing).join(", ")} on the selected ${firstMissing.label} box first.`
          : `Answer the image tags first: ${frameMissing.join(", ")}.`,
      })
      return false
    }
    setSaving(true)
    setStatus({ text: "saving…" })
    try {
      const im = imgRef.current
      const res = await api.post<TaskData>(`/api/label/projects/${ctx.pk}/tasks/${data.id}`, {
        boxes: boxesRef.current, frame_tags: frameRef.current,
        width: im?.naturalWidth || data.width, height: im?.naturalHeight || data.height,
      })
      dirtyRef.current = false
      setDirty(false)
      setStatus({ text: `saved ${res.boxes.length} box${res.boxes.length === 1 ? "" : "es"} to Label Studio` })
      onSaved(res)
      return true
    } catch (e) {
      setStatus({ text: (e as Error).message, error: true })
      toast.error((e as Error).message)
      return false
    } finally {
      setSaving(false)
    }
  }, [ctx.can_change, ctx.pk, data.height, data.id, data.width, frameSpecs, missingFor, onSaved])

  /** Leave this image for image `i`, saving first when something changed. */
  const leave = useCallback(async (i: number) => {
    if (i < 0 || i >= total || i === index) return
    if (dirtyRef.current && !(await save())) return
    goTo(i)
  }, [goTo, index, save, total])
  /** Save even when nothing changed — accepting a pre-annotation or an empty image as labelled. */
  const saveAndNext = useCallback(async () => {
    if (!(await save())) return
    const n = nextOpen()
    goTo(n >= 0 ? n : Math.min(total - 1, index + 1))
  }, [goTo, index, nextOpen, save, total])

  useEffect(() => {
    if (!dirty) return
    const h = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = "" }
    window.addEventListener("beforeunload", h)
    return () => window.removeEventListener("beforeunload", h)
  }, [dirty])
  const blocker = useBlocker(({ currentLocation, nextLocation }) => dirty && currentLocation.pathname !== nextLocation.pathname)
  useEffect(() => {
    if (blocker.state !== "blocked") return
    if (window.confirm("Leave without saving this image's labels?")) blocker.proceed()
    else blocker.reset()
  }, [blocker])

  // ── keys ──
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {})
  keyRef.current = (e: KeyboardEvent) => {
    if (typing(e) || e.altKey || saving) return
    const k = e.key
    if ((e.ctrlKey || e.metaKey) && (k === "z" || k === "Z")) { undo(); e.preventDefault(); return }
    if ((e.ctrlKey || e.metaKey) && (k === "s" || k === "S")) { void save(); e.preventDefault(); return }
    if ((e.ctrlKey || e.metaKey) && k === "Enter") { void saveAndNext(); e.preventDefault(); return }
    if (e.ctrlKey || e.metaKey) return
    if (k === "d" || k === "D" || k === "ArrowRight") void leave(index + 1)
    else if (k === "a" || k === "A" || k === "ArrowLeft") void leave(index - 1)
    else if (k === "n" || k === "N") { const n = nextOpen(); if (n >= 0) void leave(n) }
    else if (k === "0") resetZoom()
    else if (k === "+" || k === "=") zoomBy(1.25)
    else if (k === "-" || k === "_") zoomBy(0.8)
    else if ((k === "Delete" || k === "Backspace") && selectedRef.current && ctx.can_change) deleteBox(selectedRef.current)
    else if (k === "Escape") { setSelected(null); dragRef.current = null; drawRef.current() }
    else if (k === "Tab") {
      const bs = boxesRef.current
      if (!bs.length) return
      const i = bs.findIndex((b) => b.id === selectedRef.current)
      setSelected(bs[(i + (e.shiftKey ? bs.length - 1 : 1)) % bs.length].id)
    } else if (/^[1-9]$/.test(k) && ctx.classes[Number(k) - 1]) {
      const name = ctx.classes[Number(k) - 1]
      setCls(name)
      if (selectedRef.current && ctx.can_change) relabel(selectedRef.current, name)
    } else return
    e.preventDefault()
  }
  useEffect(() => {
    const on = (e: KeyboardEvent) => keyRef.current(e)
    window.addEventListener("keydown", on)
    return () => window.removeEventListener("keydown", on)
  }, [])

  const sel = boxes.find((b) => b.id === selected) ?? null
  const selSpecs = sel ? regionSpecs.filter((s) => applies(s, sel.label)) : []
  const sourceNote = data.source === "prediction" ? "Pre-annotation (a prediction): save to keep it as the label."
    : data.source === "none" ? (data.state === "skipped" ? "Skipped in Label Studio: saving labels it." : "Not labelled yet.")
    : `Labelled${data.updated_at ? ` · saved ${data.updated_at.replace("T", " ").slice(0, 16)}` : ""}`

  return (
    <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_320px]">
      <div className="flex min-w-0 flex-col gap-2">
        <div className="relative h-[72vh] overflow-hidden rounded-md bg-black">
          <img ref={imgRef} src={imageUrl(ctx.pk, data.name)} alt={data.name} draggable={false}
            onLoad={() => applyView(viewRef.current)}
            className="block size-full select-none object-contain" />
          <canvas ref={canvasRef} aria-label="Box editor" className="absolute inset-0 size-full touch-none select-none"
            onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp}
            onContextMenu={(e) => e.preventDefault()} onAuxClick={(e) => e.preventDefault()} />
          {zoom > 1 && (
            <button type="button" onClick={resetZoom} title="Reset zoom (0)"
              className="absolute right-2 top-2 rounded-[3px] bg-black/70 px-2 py-0.5 text-[12px] font-semibold text-white hover:bg-black/90">
              <span className="num">{zoom.toFixed(1)}×</span> <span className="text-muted-foreground">reset 0</span>
            </button>
          )}
        </div>

        <div className={cn(PANEL, "flex flex-wrap items-center gap-x-2.5 gap-y-2 px-3 py-2 text-[12.5px]")}>
          <Button variant="outline" size="sm" onClick={() => void leave(index - 1)} disabled={index === 0 || saving}>
            <ChevronLeft className="size-3.5" />Prev <Kbd>A</Kbd>
          </Button>
          <Button variant="outline" size="sm" onClick={() => void leave(index + 1)} disabled={index >= total - 1 || saving}>
            Next <Kbd>D</Kbd><ChevronRight className="size-3.5" />
          </Button>
          <Button variant="outline" size="sm" onClick={() => { const n = nextOpen(); if (n >= 0) void leave(n) }} disabled={saving}
            title="Next image that is not labelled or skipped">
            <SkipForward className="size-3.5" />Next unlabelled <Kbd>N</Kbd>
          </Button>
          <span className="num min-w-0 truncate text-[13px] text-foreground" title={data.name}>
            {index + 1} <span className="text-muted-foreground">/ {total}</span>
            <span className="ml-2 text-muted-foreground">{data.name}</span>
          </span>
          <span className="ml-auto flex items-center gap-2">
            <Button size="sm" variant="outline" disabled={!ctx.can_change || saving} onClick={() => void save()}>Save <Kbd>Ctrl S</Kbd></Button>
            <Button size="sm" disabled={!ctx.can_change || saving} onClick={() => void saveAndNext()}>Save &amp; next <Kbd>Ctrl ↵</Kbd></Button>
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 text-[12px]">
          <span className={cn(data.source === "annotation" ? "text-state-ok" : data.source === "prediction" ? "text-state-warn" : "text-muted-foreground")}>
            {STATE_LABEL[data.state]} · {sourceNote}
          </span>
          {data.kept > 0 && <span className="text-muted-foreground">{data.kept} polygon/keypoint region{data.kept === 1 ? "" : "s"} kept as is (not editable here)</span>}
          {status && <span role="status" className={cn("ml-auto", status.error ? "text-state-err" : dirty ? "text-state-warn" : "text-muted-foreground")}>{status.text}</span>}
        </div>
      </div>

      <div className="flex min-w-0 flex-col gap-3">
        <div className={cn(PANEL, "flex flex-col gap-2 p-3 text-[12.5px]")}>
          <SectionLabel>Class for new boxes</SectionLabel>
          <div className="flex flex-wrap gap-1.5">
            {ctx.classes.map((c, i) => (
              <button key={c} type="button" onClick={() => { setCls(c); if (sel && ctx.can_change) relabel(sel.id, c) }}
                className={cn("flex items-center gap-1.5 rounded-[3px] border px-2 py-1 text-[12.5px]", c === cls ? "border-fluoro text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")}>
                <span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: colorOf(c) }} />{c}{i < 9 && <span className="num text-[10.5px] text-muted-foreground">{i + 1}</span>}
              </button>
            ))}
          </div>
        </div>

        {sel && (
          <div className={cn(PANEL, "flex flex-col gap-2.5 p-3 text-[12.5px]")}>
            <div className="flex items-center justify-between">
              <SectionLabel>Box tags · <span style={{ color: colorOf(sel.label) }}>{sel.label}</span></SectionLabel>
              <Button variant="ghost" size="icon" className="size-7 hover:text-state-err" aria-label="Delete box" disabled={!ctx.can_change}
                onClick={() => deleteBox(sel.id)}><Trash2 className="size-3.5" /></Button>
            </div>
            {!selSpecs.length && <span className="text-muted-foreground">No tags for this class.</span>}
            {selSpecs.map((s) => (
              <TagField key={s.name} spec={s} value={sel.tags[s.name]} disabled={!ctx.can_change}
                onChange={(v) => setBoxTag(sel.id, s.name, v)} />
            ))}
          </div>
        )}

        <div className={cn(PANEL, "flex min-h-0 flex-col text-[12.5px]")}>
          <div className="flex items-center justify-between border-b border-graphite-800 px-3 py-2">
            <SectionLabel>Boxes · {boxes.length}</SectionLabel>
            <Button variant="ghost" size="icon" className="size-7" aria-label="Undo" title="Undo (Ctrl+Z)" disabled={!undoCount} onClick={undo}><Undo2 className="size-3.5" /></Button>
          </div>
          <ul className="max-h-[30vh] overflow-y-auto">
            {!boxes.length && <li className="px-3 py-3 text-muted-foreground">No boxes. Drag on the picture to draw one; an image with nothing to box can be saved empty.</li>}
            {boxes.map((b, i) => {
              const missing = missingFor(b)
              return (
                <li key={b.id} className={cn("flex items-center gap-2 border-b border-graphite-850 px-3 py-1.5 last:border-0", b.id === selected && "bg-graphite-850")}>
                  <span aria-hidden className="size-2.5 shrink-0 rounded-[2px]" style={{ background: colorOf(b.label) }} />
                  <button type="button" className="min-w-0 flex-1 truncate text-left text-graphite-200 hover:text-foreground" onClick={() => setSelected(b.id)}>
                    <span className="num mr-1.5 text-muted-foreground">#{i + 1}</span>{b.label}
                  </button>
                  {missing.length > 0 && <span className="shrink-0 text-[11px] text-state-warn" title={`Missing: ${missing.join(", ")}`}>{missing.length} tag{missing.length === 1 ? "" : "s"} missing</span>}
                  <Button variant="ghost" size="icon" className="size-7 shrink-0 hover:text-state-err" aria-label={`Delete box ${i + 1}`} disabled={!ctx.can_change}
                    onClick={() => deleteBox(b.id)}><Trash2 className="size-3.5" /></Button>
                </li>
              )
            })}
          </ul>
        </div>

        {frameSpecs.length > 0 && (
          <div className={cn(PANEL, "flex flex-col gap-2.5 p-3 text-[12.5px]")}>
            <SectionLabel>Image tags</SectionLabel>
            {frameSpecs.map((s) => (
              <TagField key={s.name} spec={s} value={frame[s.name]} disabled={!ctx.can_change} onChange={(v) => setFrameTag(s.name, v)} />
            ))}
          </div>
        )}

        <details className="text-[12px] leading-relaxed text-muted-foreground">
          <summary className="cursor-pointer text-graphite-200">Keys</summary>
          <ul className="mt-1.5 list-disc space-y-1 pl-5">
            <li>Drag on the picture to draw a box; drag a box or its handles to adjust it. <Kbd>1</Kbd>–<Kbd>9</Kbd> pick the class (and relabel the selected box).</li>
            <li><Kbd>A</Kbd>/<Kbd>D</Kbd> or arrows: previous / next image (saves first). <Kbd>N</Kbd> next unlabelled. <Kbd>Ctrl ↵</Kbd> save &amp; next unlabelled.</li>
            <li>Scroll to zoom, right or middle drag to pan, <Kbd>0</Kbd> resets.</li>
            <li><Kbd>Tab</Kbd> cycles boxes, <Kbd>Del</Kbd> deletes, <Kbd>Ctrl Z</Kbd> undoes, <Kbd>Ctrl S</Kbd> saves.</li>
          </ul>
        </details>
      </div>
    </div>
  )
}

const SectionLabel = ({ children }: { children: React.ReactNode }) =>
  <div className="label text-[11.5px] font-semibold uppercase tracking-[0.04em] text-muted-foreground">{children}</div>

/** One tag's control, in the widget the tag set chose. */
function TagField({ spec, value, disabled, onChange }: {
  spec: Spec; value: Answer | undefined; disabled: boolean; onChange: (v: Answer | undefined) => void
}) {
  const missing = spec.required && !answered(value)
  const list = Array.isArray(value) ? value : value != null && value !== "" ? [String(value)] : []
  const chip = (on: boolean) => cn("rounded-[3px] border px-2 py-0.5 text-[12px] disabled:opacity-50",
    on ? "border-fluoro bg-fluoro/10 text-foreground" : "border-graphite-700 text-graphite-200 hover:border-graphite-500")
  let control: React.ReactNode
  if (spec.widget === "radio" || spec.widget === "checkbox" || spec.widget === "multiselect") {
    const multi = spec.widget !== "radio"
    control = (
      <div className="flex flex-wrap gap-1">
        {spec.choices.map((c) => {
          const on = list.includes(c)
          return (
            <button key={c} type="button" disabled={disabled} className={chip(on)} aria-pressed={on}
              onClick={() => onChange(multi ? (on ? list.filter((x) => x !== c) : [...list, c]) : on ? undefined : [c])}>{c}</button>
          )
        })}
      </div>
    )
  } else if (spec.widget === "dropdown") {
    control = (
      <select value={list[0] ?? ""} disabled={disabled} onChange={(e) => onChange(e.target.value ? [e.target.value] : undefined)}
        aria-label={spec.name} className="h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12.5px]">
        <option value="">—</option>
        {spec.choices.map((c) => <option key={c} value={c}>{c}</option>)}
      </select>
    )
  } else if (spec.widget === "rating") {
    const n = typeof value === "number" ? value : 0
    control = (
      <div className="flex gap-0.5">
        {Array.from({ length: spec.max_rating || 5 }, (_, i) => i + 1).map((r) => (
          <button key={r} type="button" disabled={disabled} aria-label={`${r} of ${spec.max_rating}`} onClick={() => onChange(r === n ? undefined : r)}
            className="p-0.5 text-graphite-500 hover:text-fluoro disabled:opacity-50">
            <Star className={cn("size-4", r <= n && "fill-fluoro text-fluoro")} />
          </button>
        ))}
      </div>
    )
  } else {
    control = (
      <input defaultValue={typeof value === "string" ? value : ""} disabled={disabled} aria-label={spec.name}
        onBlur={(e) => { if (e.target.value.trim() !== (typeof value === "string" ? value : "")) onChange(e.target.value.trim() || undefined) }}
        onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur() }}
        className="h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12.5px]" />
    )
  }
  return (
    <div className="flex flex-col gap-1">
      <span className={cn("text-[12px]", missing ? "text-state-warn" : "text-graphite-200")}>
        {spec.name}{spec.required && <span aria-label="required"> *</span>}
      </span>
      {control}
    </div>
  )
}
