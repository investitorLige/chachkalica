import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Link, useParams, useSearchParams } from "react-router"
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query"
import { ArrowUpRight, ChevronLeft, ChevronRight, Eye, EyeOff } from "lucide-react"
import { api } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Skeleton } from "@/components/ui/skeleton"
import { classColor, formatAnswer, imageUrl, sourceQuery, type Frame, type LabelsContext, type Shape } from "./dsApi"
import { cutImagesUrl, type CutImagesResponse } from "@/components/visual/CutImages"
import { ConfidenceSlider } from "@/pages/evals/Stage"

/** ``dataset-evals/<pk>/frame``: what one eval's model did on one image. */
type Verdicts = {
  model: string; score_threshold: number; geom_cut: number; iou: number
  classes: Record<string, string>; has_predictions: boolean; in_eval: boolean
  gt: { row: number; class_id: number; box: number[] | null; claim: number; iou: number }[]
  predictions: { box: number[]; score: number; class_id: number; correct: boolean }[]
  error?: string
}
type OverlayBox = { box: number[]; color: string; dashed?: boolean; label: string }

/** The colours the tag-analytics gallery draws verdicts in. */
const V = { found: "#3caf50", missed: "#e63232", right: "#288cd7", wrong: "#ff9600" }

/** One image's verdicts at confidence ``conf``, as boxes to draw. */
function verdictBoxes(v: Verdicts, conf: number, shapes: Shape[] | undefined, useShapes: boolean, preds: boolean): OverlayBox[] {
  const out: OverlayBox[] = []
  for (const g of v.gt) {
    let box = g.box
    if (!box && useShapes) {
      const s = shapes?.[g.row]
      if (s) box = [s.bbox.cx - s.bbox.w / 2, s.bbox.cy - s.bbox.h / 2, s.bbox.cx + s.bbox.w / 2, s.bbox.cy + s.bbox.h / 2]
    }
    if (!box) continue
    const found = g.claim >= conf
    out.push({ box, color: found ? V.found : V.missed, label: found ? `found ${g.claim.toFixed(2)}` : g.claim >= 0 ? `missed (best ${g.claim.toFixed(2)})` : "missed" })
  }
  if (preds) {
    for (const p of v.predictions) {
      if (p.score < conf) continue
      out.push({ box: p.box, color: p.correct ? V.right : V.wrong, dashed: true, label: `${p.correct ? "" : "false "}${p.score.toFixed(2)}` })
    }
  }
  return out
}

type Filter = "all" | "labeled" | "empty" | "missing"
const FILTERS: { key: Filter; label: string; test: (c: number) => boolean }[] = [
  { key: "all", label: "All", test: () => true },
  { key: "labeled", label: "With objects", test: (c) => c > 0 },
  { key: "empty", label: "Empty", test: (c) => c === 0 },
  { key: "missing", label: "No label file", test: (c) => c < 0 },
]

/**
 * The dataset's labels, one image per screen. Rebuilds the classic
 * "Preview dataset labels" viewer: the label source is picked in place, the
 * whole dataset is one strip (objects per image) you can scrub, and every
 * box is listed beside the image with its tag answers.
 */
export function LabelPreview() {
  const { pk = "" } = useParams()
  const [params, setParams] = useSearchParams()
  const sq = sourceQuery(params).toString()
  const ctxQ = useQuery({
    queryKey: ["dataset-labels", pk, sq],
    queryFn: () => api.get<LabelsContext>(`/api/datasets/${pk}/labels${sq ? `?${sq}` : ""}`),
    placeholderData: keepPreviousData,
    staleTime: 60_000,
  })
  if (ctxQ.error) return <ErrorPanel message={(ctxQ.error as Error).message} />
  if (!ctxQ.data) return <TableSkeleton />
  return <Viewer ctx={ctxQ.data} params={params} setParams={setParams} switching={ctxQ.isFetching && ctxQ.isPlaceholderData} />
}

function Viewer({ ctx, params, setParams, switching }: {
  ctx: LabelsContext; params: URLSearchParams; setParams: ReturnType<typeof useSearchParams>[1]; switching: boolean
}) {
  const n = ctx.images.length
  const [filter, setFilter] = useState<Filter>((params.get("show") as Filter) || "all")
  const [hidden, setHidden] = useState<Set<number>>(new Set())
  const [showBoxes, setShowBoxes] = useState(true)
  const [showNames, setShowNames] = useState(true)
  const [fill, setFill] = useState(false)
  const [hot, setHot] = useState<number | null>(null)

  // ?cut=<eval>&dim=&bucket=[&from=<dataset>]: only the images of one eval-matrix
  // cut (e.g. image resolution 1080–1439p), optionally only those from one source.
  const cutPk = params.get("cut")
  const cutDim = params.get("dim")
  const cutBucket = params.get("bucket")
  const cutFrom = params.get("from")
  const cutQ = useQuery({
    queryKey: ["cut-images-one", cutPk, cutDim, cutBucket],
    queryFn: () => api.get<CutImagesResponse>(cutImagesUrl(cutPk!, cutDim, cutBucket)),
    enabled: !!cutPk,
    staleTime: 10 * 60_000,
  })
  const inCut = useMemo(() => {
    const d = cutQ.data
    if (!cutPk || !d || d.error) return null
    const names = new Set<string>()
    for (const s of d.sources) {
      if (cutFrom === null || s.dataset === cutFrom) s.images.forEach((x) => names.add(x))
      else for (const o of s.origins) if (o.dataset === cutFrom) o.images.forEach((x) => names.add(x))
    }
    const mask = new Uint8Array(n)
    ctx.images.forEach((im, i) => { if (names.has(im.split("/").pop()!)) mask[i] = 1 })
    return mask
  }, [cutQ.data, cutPk, cutFrom, ctx.images, n])
  const cutCount = useMemo(() => (inCut ? inCut.reduce((a, b) => a + b, 0) : n), [inCut, n])
  // The eval the cut came from: its model's verdicts on the image shown.
  const [showEval, setShowEval] = useState(true)
  const [showPreds, setShowPreds] = useState(true)
  const [conf, setConf] = useState<number | null>(null)
  const clearCut = () => setParams((p) => { const q = new URLSearchParams(p); for (const k of ["cut", "dim", "bucket", "from"]) q.delete(k); return q })

  const start = Number.parseInt(params.get("start") ?? "0", 10)
  const index = Number.isFinite(start) ? Math.min(Math.max(start, 0), Math.max(n - 1, 0)) : 0
  const go = useCallback((i: number) => {
    if (i < 0 || i >= n) return
    setHot(null)
    setParams((p) => { const q = new URLSearchParams(p); q.set("start", String(i)); return q }, { replace: true })
  }, [n, setParams])

  // The images the current filter steps through, in dataset order.
  const order = useMemo(() => {
    const test = FILTERS.find((f) => f.key === filter)!.test
    const out: number[] = []
    ctx.counts.forEach((c, i) => { if (test(c) && (!inCut || inCut[i])) out.push(i) })
    return out
  }, [ctx.counts, filter, inCut])
  // Opened on a cut without a position: start at its first image.
  useEffect(() => {
    if (inCut && !params.get("start") && order.length && !inCut[index]) go(order[0])
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inCut])
  const step = useCallback((d: number) => {
    if (!order.length) return
    // Next/previous member of the filtered list relative to where we are, even if we are not in it.
    let lo = 0, hi = order.length
    while (lo < hi) { const m = (lo + hi) >> 1; if (order[m] < index) lo = m + 1; else hi = m }
    const here = order[lo] === index ? lo : d > 0 ? lo - 1 : lo
    const target = order[Math.min(Math.max(here + d, 0), order.length - 1)]
    if (target !== undefined && target !== index) go(target)
  }, [order, index, go])

  const dataQuery = useMemo(() => {
    const q = new URLSearchParams({ dataset: String(ctx.dataset.pk), label_source: ctx.label_source })
    if (ctx.annotator) q.set("annotator", String(ctx.annotator))
    if (ctx.explicit_labels_path) q.set("explicit_labels_path", ctx.explicit_labels_path)
    return q.toString()
  }, [ctx])
  const fetchFrame = useCallback((i: number) => api.get<Frame>(`${ctx.urls.data}?${dataQuery}&index=${i}`), [ctx.urls.data, dataQuery])
  const frameQ = useQuery({
    queryKey: ["dataset-frame", dataQuery, index],
    queryFn: () => fetchFrame(index),
    enabled: n > 0,
    placeholderData: keepPreviousData,
    staleTime: 5 * 60_000,
  })
  // Have the neighbours ready (labels and pixels) before the key is pressed.
  const qc = useQueryClient()
  useEffect(() => {
    for (const j of [index + 1, index - 1, index + 2]) {
      if (j < 0 || j >= n) continue
      qc.prefetchQuery({ queryKey: ["dataset-frame", dataQuery, j], queryFn: () => fetchFrame(j), staleTime: 5 * 60_000 })
      const im = new Image(); im.src = imageUrl(ctx, ctx.images[j])
    }
  }, [index, n, dataQuery, fetchFrame, qc, ctx])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t.closest("input, textarea, select, [role=dialog]") || e.metaKey || e.ctrlKey || e.altKey) return
      const k = e.key
      if (k === "ArrowRight" || k === "j") { e.preventDefault(); step(e.shiftKey ? 10 : 1) }
      else if (k === "ArrowLeft" || k === "k") { e.preventDefault(); step(e.shiftKey ? -10 : -1) }
      else if (k === "Home") { e.preventDefault(); if (order.length) go(order[0]) }
      else if (k === "End") { e.preventDefault(); if (order.length) go(order[order.length - 1]) }
      else if (k === "l" || k === "b") setShowBoxes((v) => !v)
      else if (k === "n") setShowNames((v) => !v)
      else if (k === "f") setFill((v) => !v)
      else if (k === "e") setShowEval((v) => !v)
      else if (k === "p") setShowPreds((v) => !v)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [step, go, order])

  const frame = frameQ.data && frameQ.data.index === index ? frameQ.data : null
  const stale = frameQ.data && frameQ.data.index !== index ? frameQ.data : null
  const shown = frame ?? stale
  const verdictQ = useQuery({
    queryKey: ["eval-frame", cutPk, ctx.images[index]],
    queryFn: () => api.get<Verdicts>(`/api/dataset-evals/${encodeURIComponent(cutPk!)}/frame?${new URLSearchParams({ name: ctx.images[index].split("/").pop()! })}`),
    enabled: !!cutPk && n > 0,
    placeholderData: keepPreviousData,
    staleTime: 10 * 60_000,
  })
  const verdicts = verdictQ.data && !verdictQ.data.error ? verdictQ.data : null
  const cutConf = conf ?? verdicts?.score_threshold ?? 0.5
  // While the next image's verdicts load, draw nothing rather than flash the class colours.
  const evalBroken = !!verdictQ.error || !!verdictQ.data?.error
  const overlay = !cutPk || !showEval || !showBoxes || evalBroken ? null
    : verdicts && !verdictQ.isPlaceholderData ? verdictBoxes(verdicts, cutConf, shown?.shapes, ctx.label_source === "source", showPreds) : []
  const labeled = ctx.counts.filter((c) => c > 0).length
  const objects = ctx.counts.reduce((s, c) => s + Math.max(c, 0), 0)
  const missing = ctx.counts.filter((c) => c < 0).length
  const setFilterAndKeep = (f: Filter) => {
    setFilter(f)
    setParams((p) => { const q = new URLSearchParams(p); if (f === "all") q.delete("show"); else q.set("show", f); return q }, { replace: true })
  }

  return (
    <>
      <PageHeader
        title={<>Labels <span className="text-graphite-400">·</span> {ctx.dataset.name}</>}
        crumbs={[{ label: "Datasets", to: "/datasets" }, { label: ctx.dataset.name, to: `/datasets/fleet.dataset/${ctx.dataset.pk}` }, { label: "Labels" }]}
        meta={
          <>
            <span><span className="num text-graphite-200">{n.toLocaleString()}</span> images</span>
            <span><span className="num text-graphite-200">{labeled.toLocaleString()}</span> with objects</span>
            <span><span className="num text-graphite-200">{objects.toLocaleString()}</span> objects</span>
            {ctx.has_labels && missing > 0 && <span><span className="num text-state-warn">{missing.toLocaleString()}</span> without a label file</span>}
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={ctx.urls.classic}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button size="sm" asChild><Link to={`/datasets/analytics?ids=${ctx.dataset.pk}`}>Analytics</Link></Button>
          </>
        }
      />

      <SourceBar ctx={ctx} params={params} setParams={setParams} switching={switching} />

      {cutPk && (
        <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-[4px] border border-fluoro/50 bg-graphite-900 px-3 py-2 text-[12.5px]">
          <span className="label text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">Eval cut</span>
          {cutQ.isLoading ? <span className="animate-pulse text-muted-foreground">finding the images…</span>
            : cutQ.error || cutQ.data?.error ? <span className="text-state-err">{cutQ.data?.error ?? (cutQ.error as Error).message} Showing every image.</span>
            : (
              <span className="text-graphite-200">
                <span className="text-fluoro">{cutQ.data!.label}</span>
                {cutFrom !== null && <> · from <span className="text-foreground">{cutFrom || "an unknown source"}</span></>}
                {" "}· <span className="num text-foreground">{cutCount.toLocaleString()}</span> images
              </span>
            )}
          <button onClick={clearCut} className="ml-auto text-graphite-200 underline underline-offset-4 hover:text-foreground">Show the whole dataset</button>
        </div>
      )}

      {n === 0 ? (
        <ErrorPanel message="This dataset has no images." />
      ) : (
        <>
          <DatasetStrip counts={ctx.counts} index={index} order={order} filtered={filter !== "all" || !!inCut} onPick={go} names={ctx.images} />

          <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
            <section aria-label="Image" className="min-w-0">
              <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-2">
                <nav aria-label="Which images" className="flex items-center gap-0.5 rounded-[4px] bg-graphite-900 p-0.5 text-[12.5px]">
                  {FILTERS.map((f) => {
                    const count = ctx.counts.filter((c, i) => f.test(c) && (!inCut || inCut[i])).length
                    if (f.key !== "all" && !count && filter !== f.key) return null
                    return (
                      <button key={f.key} onClick={() => setFilterAndKeep(f.key)}
                        className={cn("rounded-[3px] px-2 py-1", filter === f.key ? "bg-graphite-700 text-foreground" : "text-graphite-400 hover:text-graphite-200")}>
                        {f.label} <span className="num text-[11.5px] text-muted-foreground">{count.toLocaleString()}</span>
                      </button>
                    )
                  })}
                </nav>
                <div className="ml-auto flex items-center gap-1 text-[12.5px]">
                  <Toggle on={showBoxes} onClick={() => setShowBoxes((v) => !v)} k="L">Boxes</Toggle>
                  <Toggle on={showNames} onClick={() => setShowNames((v) => !v)} k="N" disabled={!showBoxes}>Names</Toggle>
                  <Toggle on={fill} onClick={() => setFill((v) => !v)} k="F" disabled={!showBoxes || !!overlay}>Fill</Toggle>
                  {cutPk && <Toggle on={showEval} onClick={() => setShowEval((v) => !v)} k="E" disabled={!showBoxes}>Eval</Toggle>}
                  {cutPk && <Toggle on={showPreds} onClick={() => setShowPreds((v) => !v)} k="P" disabled={!showBoxes || !showEval}>Predictions</Toggle>}
                </div>
              </div>
              <Stage ctx={ctx} name={ctx.images[index]} frame={showBoxes ? shown : null} loading={!frame && frameQ.isFetching}
                hidden={hidden} names={showNames} fill={fill} hot={hot} setHot={setHot} overlay={overlay}
                onPrev={() => step(-1)} onNext={() => step(1)} />
              <Filmstrip ctx={ctx} index={index} order={order} onPick={go} />
            </section>

            <Side ctx={ctx} index={index} frame={frame} order={order} go={go} hidden={hidden} setHidden={setHidden}
              hot={hot} setHot={setHot} error={frameQ.error as Error | null}
              top={cutPk ? <EvalPanel q={verdictQ} verdicts={verdicts} conf={cutConf} setConf={setConf} on={showEval} /> : null} />
          </div>
        </>
      )}
    </>
  )
}

function Toggle({ on, onClick, k, disabled, children }: { on: boolean; onClick: () => void; k: string; disabled?: boolean; children: React.ReactNode }) {
  return (
    <button onClick={onClick} disabled={disabled} aria-pressed={on} title={`${children} (${k})`}
      className={cn("flex items-center gap-1.5 rounded-[3px] px-2 py-1 disabled:opacity-40",
        on ? "bg-graphite-800 text-foreground" : "text-graphite-400 hover:text-graphite-200")}>
      {on ? <Eye className="size-3.5" /> : <EyeOff className="size-3.5" />}{children}
      <kbd className="num rounded-[2px] border border-graphite-700 px-1 text-[10px] text-muted-foreground">{k}</kbd>
    </button>
  )
}

// ── where the labels come from ───────────────────────────────────────────────

function SourceBar({ ctx, params, setParams, switching }: {
  ctx: LabelsContext; params: URLSearchParams; setParams: ReturnType<typeof useSearchParams>[1]; switching: boolean
}) {
  const [path, setPath] = useState(ctx.explicit_labels_path)
  const pick = (source: string, annotator?: number | null, explicit?: string) => {
    const q = new URLSearchParams(params)
    q.set("label_source", source)
    if (annotator) q.set("annotator", String(annotator)); else q.delete("annotator")
    if (explicit) q.set("explicit_labels_path", explicit); else q.delete("explicit_labels_path")
    setParams(q)
  }
  const synced = ctx.annotators.filter((a) => a.labels > 0 || a.pk === ctx.annotator)
  const chip = (on: boolean) => cn("relative rounded-[3px] px-2.5 py-1.5 text-left", on ? "band-v bg-graphite-800 pl-3.5 text-foreground" : "text-graphite-200 hover:bg-graphite-900")
  return (
    <div className="mb-3">
      <nav aria-label="Label source" className={cn("flex flex-wrap items-center gap-1 text-[12.5px]", switching && "opacity-60")}>
        <span className="label mr-1 text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">Labels from</span>
        <button className={chip(ctx.label_source === "source")} onClick={() => pick("source")}>
          source labels{!ctx.has_source_labels && <span className="ml-1 text-muted-foreground">(none)</span>}
        </button>
        {synced.map((a) => (
          <button key={a.pk} className={chip(ctx.label_source === "annotator" && ctx.annotator === a.pk)} onClick={() => pick("annotator", a.pk)}>
            {a.username} <span className="num ml-0.5 text-muted-foreground">{a.labels.toLocaleString()}</span>
          </button>
        ))}
        <form className="ml-1 flex items-center gap-1" onSubmit={(e) => { e.preventDefault(); if (path.trim()) pick("explicit", null, path.trim()) }}>
          <Input value={path} onChange={(e) => setPath(e.target.value)} placeholder="or an explicit labels path…" aria-label="Explicit labels path"
            className={cn("num h-8 w-72 text-[12px]", ctx.label_source === "explicit" && "border-fluoro/60")} />
          <Button type="submit" size="sm" variant="outline" disabled={!path.trim()}>Use</Button>
        </form>
      </nav>
      {ctx.problem ? (
        <p className="mt-2 text-[12.5px] text-state-warn">{ctx.problem} Showing the images without labels.</p>
      ) : ctx.label_dir ? (
        <p className="num mt-1.5 truncate text-[11.5px] text-muted-foreground" title={ctx.label_dir}>{ctx.label_dir}</p>
      ) : null}
      <p className="mt-1 text-[12px] text-muted-foreground">
        Tag sets: {ctx.tag_sets.length ? <span className="text-graphite-200">{ctx.tag_sets.join(", ")}</span> : "none, boxes only"}
        {ctx.tag_names.length > 0 && <> · {ctx.tag_names.join(", ")}</>}
      </p>
    </div>
  )
}

// ── the whole dataset as one strip ───────────────────────────────────────────

/**
 * One column per image (or per bin of images on a big dataset): height is how
 * many objects it holds. Empty label files sit on the baseline in graphite,
 * images with no label file in orange. Images outside the filter dim. Click
 * or drag to scrub; the tape marks where you are.
 */
function DatasetStrip({ counts, index, order, filtered, onPick, names }: {
  counts: number[]; index: number; order: number[]; filtered: boolean; onPick: (i: number) => void; names: string[]
}) {
  const wrap = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [width, setWidth] = useState(0)
  const [hover, setHover] = useState<{ x: number; i: number } | null>(null)
  const dragging = useRef(false)
  const n = counts.length
  const H = 56, BASE = 6
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(() => setWidth(el.clientWidth))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const inFilter = useMemo(() => {
    if (!filtered) return null
    const s = new Uint8Array(n)
    for (const i of order) s[i] = 1
    return s
  }, [order, filtered, n])
  const max = useMemo(() => Math.max(1, ...counts), [counts])

  useEffect(() => {
    const c = canvas.current
    if (!c || !width) return
    const dpr = window.devicePixelRatio || 1
    c.width = Math.round(width * dpr); c.height = H * dpr
    const g = c.getContext("2d")!
    g.scale(dpr, dpr)
    g.clearRect(0, 0, width, H)
    const css = getComputedStyle(document.documentElement)
    const fluoro = css.getPropertyValue("--fluoro").trim() || "#c8f031"
    const err = css.getPropertyValue("--state-err").trim() || "#f97316"
    const grey = css.getPropertyValue("--graphite-600").trim() || "#555"
    const bins = Math.min(n, Math.max(1, Math.floor(width / 2)))
    const bw = width / bins
    for (let b = 0; b < bins; b++) {
      const from = Math.floor((b * n) / bins), to = Math.max(from + 1, Math.floor(((b + 1) * n) / bins))
      let sum = 0, labeled = 0, miss = 0, empty = 0, members = 0
      for (let i = from; i < to; i++) {
        const v = counts[i]
        if (inFilter && inFilter[i]) members++
        if (v < 0) miss++
        else if (v === 0) empty++
        else { sum += v; labeled++ }
      }
      const span = to - from
      g.globalAlpha = inFilter && !members ? 0.22 : 1
      if (labeled) {
        const h = Math.max(2, Math.sqrt(sum / labeled / max) * (H - BASE - 2))
        g.fillStyle = fluoro
        g.globalAlpha *= 0.35 + 0.65 * (labeled / span)
        g.fillRect(b * bw, H - BASE - h, Math.max(1, bw - (bw > 3 ? 1 : 0)), h)
        g.globalAlpha = inFilter && !members ? 0.22 : 1
      }
      if (miss) { g.fillStyle = err; g.fillRect(b * bw, H - BASE + 2, Math.max(1, bw), BASE - 2) }
      else if (empty) { g.fillStyle = grey; g.fillRect(b * bw, H - BASE + 2, Math.max(1, bw), BASE - 2) }
    }
    g.globalAlpha = 1
  }, [counts, width, n, max, inFilter])

  const at = (clientX: number) => {
    const r = wrap.current!.getBoundingClientRect()
    const x = Math.min(Math.max(clientX - r.left, 0), r.width - 1)
    return { x, i: Math.min(n - 1, Math.floor((x / r.width) * n)) }
  }
  const x = n > 1 ? ((index + 0.5) / n) * width : width / 2
  const hc = hover ? counts[hover.i] : 0
  return (
    <div className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-2.5">
      <div className="mb-1.5 flex items-center gap-4 text-[11.5px] text-muted-foreground">
        <span className="label font-semibold uppercase tracking-[0.06em]">The whole dataset</span>
        <span className="flex items-center gap-1.5"><i className="inline-block size-2 bg-fluoro" />objects per image</span>
        <span className="flex items-center gap-1.5"><i className="inline-block size-2 bg-graphite-600" />empty</span>
        <span className="flex items-center gap-1.5"><i className="inline-block size-2 bg-state-err" />no label file</span>
        <span className="num ml-auto">max {max}</span>
      </div>
      <div ref={wrap} className="relative cursor-ew-resize touch-none select-none" style={{ height: H }}
        onPointerDown={(e) => { dragging.current = true; (e.target as HTMLElement).setPointerCapture(e.pointerId); onPick(at(e.clientX).i) }}
        onPointerMove={(e) => { const p = at(e.clientX); setHover(p); if (dragging.current) onPick(p.i) }}
        onPointerUp={() => { dragging.current = false }}
        onPointerLeave={() => setHover(null)}
        role="slider" aria-label="Image in the dataset" aria-valuemin={1} aria-valuemax={n} aria-valuenow={index + 1} tabIndex={-1}>
        <canvas ref={canvas} className="absolute inset-0 h-full w-full" />
        {/* the tape: where you are */}
        <div className="pointer-events-none absolute inset-y-[-3px] w-[5px] -translate-x-1/2"
          style={{ left: x, background: "linear-gradient(90deg, var(--fluoro) 0 1px, var(--tape) 1px 4px, var(--fluoro) 4px 5px)" }} />
        {hover && (
          <div className="pointer-events-none absolute -top-1 z-10 -translate-y-full whitespace-nowrap rounded-[3px] border border-graphite-700 bg-graphite-850 px-2 py-1 text-[11.5px] shadow-lg"
            style={{ left: Math.min(Math.max(hover.x, 80), width - 80), transform: "translate(-50%, -100%)" }}>
            <span className="num text-muted-foreground">#{(hover.i + 1).toLocaleString()}</span>{" "}
            <span className="num text-graphite-200">{names[hover.i]}</span>{" "}
            <span className={cn("num", hc < 0 ? "text-state-err" : hc === 0 ? "text-muted-foreground" : "text-fluoro")}>
              {hc < 0 ? "no label file" : hc === 0 ? "empty" : `${hc} object${hc === 1 ? "" : "s"}`}
            </span>
          </div>
        )}
      </div>
    </div>
  )
}

// ── the image and its boxes ──────────────────────────────────────────────────

function Stage({ ctx, name, frame, loading, hidden, names, fill, hot, setHot, onPrev, onNext, overlay }: {
  ctx: LabelsContext; name: string; frame: Frame | null; loading: boolean; hidden: Set<number>; names: boolean; fill: boolean
  hot: number | null; setHot: (i: number | null) => void; onPrev: () => void; onNext: () => void
  /** Eval verdict boxes, drawn instead of the class-coloured labels. */
  overlay?: OverlayBox[] | null
}) {
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null)
  const [broken, setBroken] = useState(false)
  useEffect(() => { setBroken(false) }, [name])
  const W = frame?.width ?? natural?.w ?? 1000
  const H = frame?.height ?? natural?.h ?? 750
  // Fit the image box into the stage ourselves so the overlay shares its exact pixels.
  const stage = useRef<HTMLDivElement>(null)
  const [box, setBox] = useState({ w: 0, h: 0 })
  useEffect(() => {
    const el = stage.current
    if (!el) return
    const ro = new ResizeObserver(() => setBox({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const scale = box.w && box.h ? Math.min(box.w / W, box.h / H) : 0
  const shapes = (frame?.shapes ?? []).map((s, i) => ({ s, i })).filter(({ s }) => !hidden.has(s.class_id))
  return (
    <div ref={stage} className="relative grid min-h-[320px] place-items-center overflow-hidden rounded-md border border-graphite-800 bg-black" style={{ height: "min(68vh, 760px, 75vw)" }}>
      {broken ? (
        <p className="text-[13px] text-state-err">This image could not be loaded.</p>
      ) : (
        <div className="relative" style={{ width: W * scale, height: H * scale }}>
          <img key={name} src={imageUrl(ctx, name)} alt={name} draggable={false}
            onLoad={(e) => setNatural({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
            onError={() => setBroken(true)}
            className="absolute inset-0 h-full w-full object-contain" />
          {overlay && (
            <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
              {overlay.map((o, i) => {
                const r = { x: o.box[0] * W, y: o.box[1] * H, width: Math.max((o.box[2] - o.box[0]) * W, 1), height: Math.max((o.box[3] - o.box[1]) * H, 1) }
                return (
                  <g key={i}>
                    <rect {...r} fill="none" stroke="black" strokeOpacity={0.55} strokeWidth={4} vectorEffect="non-scaling-stroke" />
                    <rect {...r} fill="none" stroke={o.color} strokeWidth={2} strokeDasharray={o.dashed ? "6 4" : undefined} vectorEffect="non-scaling-stroke" />
                  </g>
                )
              })}
            </svg>
          )}
          {overlay && names && overlay.map((o, i) => (
            <span key={i}
              className={cn("num pointer-events-none absolute whitespace-nowrap px-1 text-[10.5px] font-medium leading-[15px] text-white", o.dashed ? "rounded-b-[2px]" : "-translate-y-full rounded-t-[2px]")}
              style={{ left: `${o.box[0] * 100}%`, top: `${(o.dashed ? Math.min(o.box[3], 0.975) : Math.max(o.box[1], 0.025)) * 100}%`, background: o.color }}>
              {o.label}
            </span>
          ))}
          {frame && !overlay && (
            <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full" onMouseLeave={() => setHot(null)}>
              {shapes.map(({ s, i }) => {
                const c = classColor(s.class_id)
                const on = hot === i
                const dim = hot !== null && !on
                const common = {
                  fill: fill || on ? c : "none", fillOpacity: on ? 0.28 : fill ? 0.18 : 0,
                  stroke: c, strokeWidth: on ? 3 : 2, strokeOpacity: dim ? 0.35 : 1,
                  vectorEffect: "non-scaling-stroke" as const, pointerEvents: "all" as const,
                  onMouseEnter: () => setHot(i), style: { cursor: "pointer" },
                }
                const halo = { fill: "none", stroke: "black", strokeOpacity: dim ? 0.2 : 0.55, strokeWidth: on ? 5 : 4, vectorEffect: "non-scaling-stroke" as const }
                if (s.kind === "polygon" && s.polygon.length >= 6) {
                  const pts = s.polygon.reduce<string[]>((acc, v, k) => { if (k % 2 === 0) acc.push(`${v * W},${s.polygon[k + 1] * H}`); return acc }, []).join(" ")
                  return <g key={i}><polygon points={pts} {...halo} /><polygon points={pts} {...common} /></g>
                }
                const b = s.bbox
                const r = { x: (b.cx - b.w / 2) * W, y: (b.cy - b.h / 2) * H, width: Math.max(b.w * W, 1), height: Math.max(b.h * H, 1) }
                return <g key={i}><rect {...r} {...halo} /><rect {...r} {...common} /></g>
              })}
            </svg>
          )}
          {frame && !overlay && names && shapes.map(({ s, i }) => {
            const [x, y] = anchor(s)
            const dim = hot !== null && hot !== i
            return (
              <span key={i} onMouseEnter={() => setHot(i)}
                className={cn("num pointer-events-auto absolute -translate-y-full whitespace-nowrap rounded-t-[2px] px-1 text-[10.5px] font-medium leading-[15px] text-white transition-opacity", dim && "opacity-30")}
                style={{ left: `${x * 100}%`, top: `${Math.max(y, 0.025) * 100}%`, background: classColor(s.class_id) }}>
                {s.tags ? `#${i + 1} ` : ""}{s.class_name}
              </span>
            )
          })}
        </div>
      )}
      {loading && <div className="pulse-run absolute left-3 top-3 h-1 w-16 rounded-full bg-fluoro" aria-label="Loading labels" />}
      <button onClick={onPrev} aria-label="Previous image"
        className="absolute left-2 top-1/2 grid size-10 -translate-y-1/2 place-items-center rounded-full bg-graphite-850/75 text-foreground hover:bg-graphite-800">
        <ChevronLeft className="size-5" />
      </button>
      <button onClick={onNext} aria-label="Next image"
        className="absolute right-2 top-1/2 grid size-10 -translate-y-1/2 place-items-center rounded-full bg-graphite-850/75 text-foreground hover:bg-graphite-800">
        <ChevronRight className="size-5" />
      </button>
    </div>
  )
}

function anchor(s: Shape): [number, number] {
  if (s.kind === "polygon" && s.polygon.length >= 6) {
    let x = 1, y = 1
    for (let k = 0; k + 1 < s.polygon.length; k += 2) { x = Math.min(x, s.polygon[k]); y = Math.min(y, s.polygon[k + 1]) }
    return [x, y]
  }
  return [s.bbox.cx - s.bbox.w / 2, s.bbox.cy - s.bbox.h / 2]
}

function Filmstrip({ ctx, index, order, onPick }: { ctx: LabelsContext; index: number; order: number[]; onPick: (i: number) => void }) {
  // Neighbours within the filter, the current image always in the middle.
  let lo = 0, hi = order.length
  while (lo < hi) { const m = (lo + hi) >> 1; if (order[m] < index) lo = m + 1; else hi = m }
  const before = order.slice(Math.max(0, lo - 4), lo)
  const after = order.slice(order[lo] === index ? lo + 1 : lo, (order[lo] === index ? lo + 1 : lo) + 4)
  const strip = [...before, index, ...after]
  return (
    <div className="mt-2 grid grid-cols-9 gap-1.5" aria-label="Neighbouring images">
      {Array.from({ length: 4 - before.length }).map((_, k) => <div key={`pad-${k}`} />)}
      {strip.map((i) => {
        const c = ctx.counts[i]
        return (
          <button key={i} onClick={() => onPick(i)} aria-current={i === index ? "true" : undefined} title={ctx.images[i]}
            className={cn("group relative overflow-hidden rounded-[3px] bg-graphite-900", i === index ? "band" : "opacity-75 hover:opacity-100")}>
            <img src={imageUrl(ctx, ctx.images[i], 200)} alt="" loading="lazy" className={cn("aspect-[4/3] w-full object-cover", i === index && "opacity-90")} />
            <span className={cn("num absolute bottom-0 right-0 rounded-tl-[2px] px-1 text-[10px]",
              c < 0 ? "bg-state-err text-black" : c === 0 ? "bg-graphite-800 text-graphite-400" : "bg-black/70 text-fluoro")}>
              {c < 0 ? "—" : c}
            </span>
          </button>
        )
      })}
    </div>
  )
}

// ── the panel beside the image ───────────────────────────────────────────────

function Side({ ctx, index, frame, order, go, hidden, setHidden, hot, setHot, error, top }: {
  ctx: LabelsContext; index: number; frame: Frame | null; order: number[]; go: (i: number) => void
  hidden: Set<number>; setHidden: (s: Set<number>) => void; hot: number | null; setHot: (i: number | null) => void; error: Error | null
  top?: React.ReactNode
}) {
  const [jump, setJump] = useState(String(index + 1))
  useEffect(() => setJump(String(index + 1)), [index])
  const pos = order.indexOf(index)
  const perClass = new Map<number, number>()
  for (const s of frame?.shapes ?? []) perClass.set(s.class_id, (perClass.get(s.class_id) ?? 0) + 1)
  const classIds = [...new Set([...ctx.classes.map((_, i) => i), ...perClass.keys()])]
  const toggle = (id: number) => { const s = new Set(hidden); if (s.has(id)) s.delete(id); else s.add(id); setHidden(s) }
  const frameTags = Object.entries(frame?.frame_tags ?? {})
  const c = ctx.counts[index]
  return (
    <aside className="flex min-w-0 flex-col gap-4 lg:sticky lg:top-[120px] lg:max-h-[calc(100vh-140px)] lg:self-start lg:overflow-y-auto">
      {top}
      <div className="rounded-md border border-graphite-800 bg-graphite-900 p-3">
        <form className="flex items-center gap-2" onSubmit={(e) => { e.preventDefault(); const v = Number.parseInt(jump, 10); if (v >= 1) go(Math.min(v, ctx.images.length) - 1) }}>
          <span className="label text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">Image</span>
          <Input value={jump} onChange={(e) => setJump(e.target.value)} inputMode="numeric" aria-label="Go to image number" className="num h-7 w-20 text-[12.5px]" />
          <span className="num text-[12.5px] text-muted-foreground">of {ctx.images.length.toLocaleString()}</span>
        </form>
        {order.length !== ctx.images.length && (
          <p className="num mt-1 text-[11.5px] text-muted-foreground">{pos >= 0 ? `${(pos + 1).toLocaleString()} of ${order.length.toLocaleString()} in this filter` : "outside the filter"}</p>
        )}
        <p className="num mt-2 break-all text-[12px] text-graphite-200">{ctx.images[index]}</p>
        <p className="num mt-1 text-[11.5px] text-muted-foreground">
          {frame?.width && frame.height ? `${frame.width} × ${frame.height} px` : frame ? "size unknown" : "…"}
          {" · "}
          <span className={cn(c < 0 ? "text-state-err" : c > 0 && "text-graphite-200")}>
            {c < 0 ? "no label file" : c === 0 ? "empty label file" : `${c} object${c === 1 ? "" : "s"}`}
          </span>
        </p>
        {error && <p className="mt-2 text-[12px] text-state-err">{error.message}</p>}
      </div>

      {ctx.has_labels && classIds.length > 0 && (
        <section aria-label="Classes">
          <h2 className="label mb-1.5 text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">Classes <span className="normal-case tracking-normal">· click to hide</span></h2>
          <ul className="flex flex-col">
            {classIds.map((id) => {
              const k = perClass.get(id) ?? 0
              const off = hidden.has(id)
              return (
                <li key={id}>
                  <button onClick={() => toggle(id)} aria-pressed={!off}
                    className={cn("flex w-full items-center gap-2 rounded-[3px] px-1.5 py-1 text-left text-[12.5px] hover:bg-graphite-900", off && "opacity-40", !k && !off && "text-muted-foreground")}>
                    <span className="size-3 shrink-0 rounded-[2px] border-2" style={{ borderColor: classColor(id), background: off ? "transparent" : `${classColor(id)}55` }} />
                    <span className={cn("truncate", off && "line-through")}>{ctx.classes[id] ?? `class ${id}`}</span>
                    <span className="num ml-auto text-[11.5px]">{k || ""}</span>
                  </button>
                </li>
              )
            })}
          </ul>
        </section>
      )}

      {frameTags.length > 0 && (
        <section aria-label="Frame tags">
          <h2 className="label mb-1.5 text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">Frame tags</h2>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[12.5px]">
            {frameTags.sort(([a], [b]) => a.localeCompare(b)).map(([k, v]) => (
              <div key={k} className="contents"><dt className="text-muted-foreground">{k}</dt><dd className="text-graphite-50">{formatAnswer(v)}</dd></div>
            ))}
          </dl>
        </section>
      )}

      {frame && frame.shapes.length > 0 && (
        <section aria-label="Objects">
          <h2 className="label mb-1.5 text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">Objects <span className="num normal-case tracking-normal">{frame.shapes.length}</span></h2>
          <ol className="flex flex-col gap-0.5" onMouseLeave={() => setHot(null)}>
            {frame.shapes.map((s, i) => {
              const px = frame.width && frame.height ? `${Math.round(s.bbox.w * frame.width)}×${Math.round(s.bbox.h * frame.height)}` : `${(s.bbox.w * s.bbox.h * 100).toFixed(1)}%`
              const off = hidden.has(s.class_id)
              return (
                <li key={i} onMouseEnter={() => setHot(i)}
                  className={cn("relative rounded-[3px] px-2 py-1 text-[12.5px]", hot === i ? "band-v bg-graphite-850 pl-3" : "hover:bg-graphite-900", off && "opacity-40")}>
                  <div className="flex items-center gap-2">
                    <span className="num w-6 text-[11px] text-muted-foreground">#{i + 1}</span>
                    <span className="size-2.5 shrink-0 rounded-[2px]" style={{ background: classColor(s.class_id) }} />
                    <span className="truncate">{s.class_name}</span>
                    {s.kind === "polygon" && <span className="text-[11px] text-muted-foreground">polygon</span>}
                    <span className="num ml-auto text-[11px] text-muted-foreground">{px}</span>
                  </div>
                  {s.tags && (
                    <dl className="ml-8 mt-0.5 flex flex-wrap gap-x-3 text-[11.5px]">
                      {Object.entries(s.tags).sort(([a], [b]) => a.localeCompare(b)).map(([k, v]) => (
                        <div key={k}><dt className="inline text-muted-foreground">{k} </dt><dd className="inline text-graphite-200">{formatAnswer(v)}</dd></div>
                      ))}
                    </dl>
                  )}
                </li>
              )
            })}
          </ol>
        </section>
      )}
      {!frame && <Skeleton className="h-40" />}

      <p className="text-[11.5px] leading-relaxed text-muted-foreground">
        <kbd className="num">←</kbd> <kbd className="num">→</kbd> step (<kbd className="num">⇧</kbd> by 10), <kbd className="num">Home</kbd>/<kbd className="num">End</kbd> ends of the filter.
        Nothing here changes the labels.
      </p>
    </aside>
  )
}

// ── the eval's verdicts on this image ────────────────────────────────────────

function EvalPanel({ q, verdicts, conf, setConf, on }: {
  q: { isLoading: boolean; error: unknown; data?: Verdicts }; verdicts: Verdicts | null
  conf: number; setConf: (v: number) => void; on: boolean
}) {
  const err = (q.error as Error | null)?.message ?? q.data?.error
  const found = verdicts ? verdicts.gt.filter((g) => g.claim >= conf).length : 0
  const shownPreds = verdicts ? verdicts.predictions.filter((p) => p.score >= conf) : []
  const right = shownPreds.filter((p) => p.correct).length
  const stat = (color: string, n: number, label: string, dashed?: boolean) => (
    <li className="flex items-center gap-2">
      <span className={cn("size-3 shrink-0 rounded-[2px] border-2", dashed && "border-dashed")} style={{ borderColor: color }} />
      <span className="text-graphite-200">{label}</span>
      <span className="num ml-auto text-foreground">{n}</span>
    </li>
  )
  return (
    <section aria-label="Eval verdicts" className={cn("rounded-md border border-fluoro/40 bg-graphite-900 p-3", !on && "opacity-60")}>
      <h2 className="label mb-1 text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">What the model did</h2>
      {q.isLoading ? <div className="h-16 animate-pulse rounded-[3px] bg-graphite-850" />
        : err ? <p className="text-[12px] text-state-err">{err}</p>
        : verdicts && (
          <>
            <p className="mb-2 truncate text-[12.5px] text-foreground" title={verdicts.model}>{verdicts.model}</p>
            {!verdicts.in_eval ? <p className="text-[12px] text-muted-foreground">This image was not in the eval.</p> : (
              <>
                <ul className="flex flex-col gap-1 text-[12px]">
                  {stat(V.found, found, "labelled, found")}
                  {stat(V.missed, verdicts.gt.length - found, "labelled, missed")}
                  {stat(V.right, right, "prediction, correct", true)}
                  {stat(V.wrong, shownPreds.length - right, "prediction, false", true)}
                </ul>
                <div className="mt-3"><ConfidenceSlider value={conf} onChange={(v) => setConf(Math.max(v, verdicts.geom_cut))} /></div>
                <p className="mt-1.5 text-[11.5px] text-muted-foreground">
                  Matched at IoU <span className="num">{verdicts.iou}</span>; the eval ran at <span className="num">{verdicts.score_threshold}</span>.
                  {!verdicts.has_predictions ? " This eval stored no prediction boxes, so only found / missed is shown."
                    : ` Prediction boxes below ${verdicts.geom_cut} were not stored.`}
                </p>
              </>
            )}
          </>
        )}
    </section>
  )
}
