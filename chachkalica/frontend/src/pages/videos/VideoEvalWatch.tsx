import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Link, useParams, useSearchParams } from "react-router"
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { ArrowUpRight, ChartLine } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { HoverLayer, useHover } from "@/components/visual/Hover"
import { Kbd, Missing, seekFrame, typing, VideoStage, type OverlayFrame, type StageHandle } from "@/pages/media/Player"
import type { LabelSource } from "@/pages/media/mediaApi"
import { resolveColor, seriesColor } from "./veaApi"

const PANEL = "rounded-md border border-graphite-800 bg-graphite-900"

/** One stored prediction: `[class, conf, x, y, w, h]`, x/y top-left, fractions of the frame. */
type Pred = [string, number, number, number, number, number]

type ClipRow = {
  pk: number
  name: string
  negative: boolean
  has_predictions: boolean
  summary: { frames_with_detection?: number; detection_frame_rate?: number | null; frames_scored?: number }
}

type WatchCtx = {
  pk: number
  title: string
  model_label: string
  pipeline: string
  frame_stride: number
  score_threshold: number
  prediction_floor: number
  status: string
  status_display: string
  test_set: string
  vlm: boolean
  clips: ClipRow[]
  clip: (ClipRow & {
    exists: boolean
    fps: number | null
    frames: number | null
    stride: number
    classes: string[]
    predictions: Record<string, Pred[]>
    error_frames: number[]
    label_sources: LabelSource[]
    stream: string
  }) | null
  urls: { classic: string }
}

/** Per clip: scored frames, and how many had their top box in each `step` bin from `lo` up. */
type ConfHist = { lo: number; step: number; clips: Record<string, { scored: number; bins: number[] }> }

/** Index of the last element of sorted `xs` that is ≤ `x`, or -1. */
function floorIndex(xs: number[], x: number) {
  let lo = 0, hi = xs.length - 1, out = -1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    if (xs[mid] <= x) { out = mid; lo = mid + 1 } else hi = mid - 1
  }
  return out
}

/**
 * A video eval's clips with the model's own boxes drawn over them — what it
 * stored for each scored frame, thresholded live (the run keeps everything
 * down to its prediction floor). Between scored frames the last answer is
 * held, as the alert rule reads it. A clip's ground-truth labels can be drawn
 * alongside, dashed.
 */
export function VideoEvalWatch() {
  const { pk = "" } = useParams()
  const [params] = useSearchParams()
  const video = params.get("video") ?? ""
  const url = `/api/media/video-evals/${pk}/watch${video ? `?video=${encodeURIComponent(video)}` : ""}`
  const q = useQuery({ queryKey: ["video-eval-watch", url], queryFn: () => api.get<WatchCtx>(url), staleTime: 30_000, placeholderData: keepPreviousData })
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  return <HoverLayer><WatchPage ctx={q.data} loading={q.isFetching} /></HoverLayer>
}

function WatchPage({ ctx, loading }: { ctx: WatchCtx; loading: boolean }) {
  const [params, setParams] = useSearchParams()
  const clip = ctx.clip
  // One threshold for the clip list's numbers and the boxes drawn. It can't go
  // under the histogram's low end (0.3): below that nothing was counted.
  const confLo = Math.max(CONF_LO, ctx.prediction_floor)
  const confDefault = Math.max(confLo, ctx.score_threshold)
  const confParam = Number(params.get("conf"))
  const threshold = params.has("conf") && Number.isFinite(confParam) ? Math.min(1, Math.max(confLo, confParam)) : confDefault
  const setThreshold = useCallback((t: number) => setParams((p) => {
    const n = new URLSearchParams(p)
    if (Math.abs(t - confDefault) < 1e-9) n.delete("conf"); else n.set("conf", t.toFixed(2))
    return n
  }, { replace: true }), [setParams, confDefault])
  const histUrl = `/api/media/video-evals/${ctx.pk}/watch/confidence`
  const hist = useQuery({ queryKey: ["video-eval-watch-conf", histUrl], queryFn: () => api.get<ConfHist>(histUrl), staleTime: 60_000, enabled: !ctx.vlm })
  const [show, setShow] = useState(true)
  const gtName = params.get("gt") ?? ""
  const gt = clip?.label_sources.find((s) => s.name === gtName)
  const [frame, setFrame] = useState(0)
  const [duration, setDuration] = useState(0)
  const stage = useRef<StageHandle>(null)

  const fps = clip?.fps || gt?.fps || 25
  const frameCount = clip?.frames || (duration ? Math.round(duration * fps) : 1)
  const scored = useMemo(() => Object.keys(clip?.predictions ?? {}).map(Number).sort((a, b) => a - b), [clip])
  const classes = useMemo(() => {
    const out = [...(clip?.classes ?? [])]
    for (const c of gt?.classes ?? []) if (!out.includes(c)) out.push(c)
    return out
  }, [clip, gt])
  const colors = useMemo(() => classes.map((_, i) => resolveColor(seriesColor(i))), [classes])
  const colorOf = useCallback((label: string) => colors[classes.indexOf(label)] ?? "#ccc", [colors, classes])

  /** The scored frame whose answer is on screen at `f`: the last one at or before it, held at most one stride. */
  const answerAt = useCallback((f: number) => {
    const i = floorIndex(scored, f)
    if (i < 0 || f - scored[i] >= Math.max(1, clip?.stride ?? 1)) return null
    return scored[i]
  }, [scored, clip])

  const overlay = useCallback((o: OverlayFrame) => {
    if (!clip || !show) return
    const f = Math.max(0, Math.floor(o.time * fps + 1e-3))
    const { g } = o
    g.font = "12px 'JetBrains Mono', monospace"
    const tag = (text: string, color: string, x0: number, y0: number) => {
      const tw = g.measureText(text).width + 8
      g.fillStyle = "rgba(0,0,0,0.72)"
      g.fillRect(x0, y0, tw, 17)
      g.fillStyle = color
      g.fillRect(x0, y0, 3, 17)
      g.fillStyle = "#fff"
      g.fillText(text, x0 + 6, y0 + 13)
      return tw
    }
    // Ground truth underneath, dashed.
    if (gt) {
      g.lineWidth = 1.5
      g.setLineDash([6, 4])
      for (const [label, x, y, bw, bh] of gt.boxes[String(f)] ?? []) {
        g.strokeStyle = colorOf(label)
        g.strokeRect(o.ox + x * o.vw, o.oy + y * o.vh, bw * o.vw, bh * o.vh)
      }
      g.setLineDash([])
    }
    const at = answerAt(f)
    if (at === null) return
    g.lineWidth = 2
    let chipX = o.ox + 6
    for (const [label, conf, x, y, bw, bh] of clip.predictions[String(at)] ?? []) {
      if (conf < threshold) continue
      const color = colorOf(label)
      const text = ctx.vlm && conf >= 1 ? label : `${label} ${conf.toFixed(2)}`
      if (bw >= 0.999 && bh >= 0.999) {
        // A VLM answer: a class named for the whole frame, not a place in it.
        chipX += tag(text, color, chipX, o.oy + 6) + 4
        continue
      }
      const x0 = o.ox + x * o.vw, y0 = o.oy + y * o.vh
      g.strokeStyle = color
      g.strokeRect(x0, y0, bw * o.vw, bh * o.vh)
      tag(text, color, x0, y0 > 18 ? y0 - 18 : y0)
    }
  }, [clip, show, gt, fps, threshold, answerAt, colorOf, ctx.vlm])

  useEffect(() => { stage.current?.redraw() }, [overlay])

  const go = useCallback((f: number) => {
    const v = stage.current?.video
    if (v) seekFrame(v, f, fps, frameCount)
  }, [fps, frameCount])

  // Scored frames with at least one box over the threshold, for the strip and N/P.
  const hits = useMemo(
    () => scored.filter((f) => (clip?.predictions[String(f)] ?? []).some((b) => b[1] >= threshold)),
    [scored, clip, threshold],
  )

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return
      const k = e.key
      if (k === "," || k === ".") {
        stage.current?.video?.pause()
        go(frame + (k === "," ? -1 : 1))
      } else if (k === "n" || k === "N" || k === "p" || k === "P") {
        stage.current?.video?.pause()
        const next = k.toLowerCase() === "n" ? hits.find((f) => f > frame) : [...hits].reverse().find((f) => f < frame)
        if (next !== undefined) go(next)
      } else if (k === "l" || k === "L") {
        setShow((s) => !s)
      } else return
      e.preventDefault()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [frame, go, hits])

  const pickClip = (pk: number) => setParams((p) => { const n = new URLSearchParams(p); n.set("video", String(pk)); return n }, { replace: true })
  const at = answerAt(frame)
  const now = at === null ? [] : (clip?.predictions[String(at)] ?? []).filter((b) => b[1] >= threshold)

  return (
    <>
      <PageHeader
        title="Model boxes"
        crumbs={[{ label: "Video", to: "/video" }, { label: "Video evals", to: "/video/videos.videoevalrun" }, { label: ctx.title, to: `/video/videos.videoevalrun/${ctx.pk}` }, { label: "Watch" }]}
        meta={
          <>
            <span><span className="text-graphite-200">{ctx.model_label}</span> <span className="num">[{ctx.pipeline}]</span></span>
            <span>on <span className="text-graphite-200">{ctx.test_set}</span></span>
            <span>every <span className="num text-graphite-200">{ctx.frame_stride}</span> frame(s)</span>
            <StatusBadge status={ctx.status} detail={ctx.status_display} />
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={classicUrl(ctx.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button size="sm" variant="outline" asChild><Link to={`/video-evals/${ctx.pk}`}><ChartLine className="size-3.5" />Alerts &amp; false alarms</Link></Button>
            {clip && <Button size="sm" variant="outline" asChild><Link to={`/play/video/${clip.pk}`}>Source clip</Link></Button>}
          </>
        }
      />
      <div className="flex flex-col gap-4 lg:flex-row lg:items-start">
        <ClipList clips={ctx.clips} active={clip?.pk} onPick={pickClip}
          conf={ctx.vlm ? null : { threshold, lo: confLo, def: confDefault, set: setThreshold, hist: hist.data, loading: hist.isLoading, error: hist.error ? (hist.error as Error).message : null }} />

        <div className={cn("flex min-w-0 max-w-[1100px] flex-1 flex-col gap-3", loading && "opacity-70")}>
          {!clip ? (
            <Missing>This video eval has no clips.</Missing>
          ) : !clip.has_predictions ? (
            <Missing>No predictions stored for <strong>{clip.name}</strong> — the run has not scored it (status: {ctx.status_display}).</Missing>
          ) : !clip.exists ? (
            <Missing>The file for <strong>{clip.name}</strong> is no longer on disk, so there is nothing to draw on.</Missing>
          ) : (
            <>
              <VideoStage key={clip.pk} ref={stage} src={classicUrl(clip.stream)} autoPlay label={`Video ${clip.name} with model boxes`}
                overlay={overlay}
                onTime={(t) => {
                  const f = Math.max(0, Math.floor(t * fps + 1e-3))
                  setFrame((p) => (p === f ? p : f))
                  const d = stage.current?.video?.duration
                  if (d && Number.isFinite(d)) setDuration((p) => (p === d ? p : d))
                }} />
              <div className={cn(PANEL, "px-3.5 py-3")}>
                <DetectionStrip frames={frameCount} frame={frame} stride={Math.max(1, clip.stride)} hits={hits} errors={clip.error_frames} gt={gt} onSeek={go}
                  count={(f) => { const a = answerAt(f); return a === null ? 0 : (clip.predictions[String(a)] ?? []).filter((b) => b[1] >= threshold).length }} />
                <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-[12.5px]">
                  <label className="flex items-center gap-2">
                    <input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} className="accent-[var(--fluoro)]" />
                    Show boxes <Kbd>L</Kbd>
                  </label>
                  {!ctx.vlm && (
                    <label className="flex items-center gap-2">
                      <span className="text-muted-foreground">Confidence ≥</span>
                      <input type="range" min={confLo} max={1} step={0.01} value={threshold}
                        onChange={(e) => setThreshold(Number(e.target.value))} className="w-36 accent-[var(--fluoro)]" aria-label="Confidence threshold" />
                      <span className="num w-10 text-graphite-200">{threshold.toFixed(2)}</span>
                      {threshold !== confDefault && (
                        <button type="button" className="text-muted-foreground underline-offset-2 hover:text-foreground hover:underline" onClick={() => setThreshold(confDefault)}>
                          reset to {confDefault === ctx.score_threshold ? `run's ${ctx.score_threshold}` : confDefault}
                        </button>
                      )}
                    </label>
                  )}
                  <label className="flex items-center gap-2">
                    <span className="text-muted-foreground">Ground truth</span>
                    <select value={gt?.name ?? ""} disabled={!clip.label_sources.length}
                      onChange={(e) => setParams((p) => { const n = new URLSearchParams(p); if (e.target.value) n.set("gt", e.target.value); else n.delete("gt"); return n }, { replace: true })}
                      className="h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]">
                      <option value="">{clip.label_sources.length ? "none" : "no labels on disk"}</option>
                      {clip.label_sources.map((s) => <option key={s.name} value={s.name}>{s.name} (dashed)</option>)}
                    </select>
                  </label>
                  <span className="num min-w-[220px] text-graphite-200">
                    frame {frame}{clip.frames ? ` / ${clip.frames - 1}` : ""} · {at === null ? "not scored" : `${now.length} box${now.length === 1 ? "" : "es"}${at !== frame ? ` (from ${at})` : ""}`}
                  </span>
                </div>
                <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1 text-[12px] text-muted-foreground">
                  <span><Kbd>,</Kbd> / <Kbd>.</Kbd> one frame back / forward</span>
                  <span><Kbd>P</Kbd> / <Kbd>N</Kbd> previous / next detection</span>
                  {classes.length > 0 && (
                    <span className="ml-auto flex flex-wrap items-center gap-x-3 gap-y-1">
                      {classes.map((c, i) => (
                        <span key={c} className="flex items-center gap-1.5"><span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: seriesColor(i) }} />{c}</span>
                      ))}
                    </span>
                  )}
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </>
  )
}

type ClipKind = "all" | "positive" | "negative"
type ClipResult = "all" | "fired" | "silent" | "unscored"
type ClipSort = "name" | "rate-desc" | "rate-asc" | "fired-desc" | "scored-desc"

const SORTS: Record<ClipSort, string> = {
  name: "Name",
  "rate-desc": "Fire rate ↓",
  "rate-asc": "Fire rate ↑",
  "fired-desc": "Frames fired ↓",
  "scored-desc": "Frames scored ↓",
}

/** Lowest confidence the clip list's slider reaches — the histogram's low end. */
const CONF_LO = 0.3

type ConfControl = {
  threshold: number; lo: number; def: number; set: (t: number) => void
  hist?: ConfHist; loading: boolean; error: string | null
}

type ClipStats = { fired: number; scored: number | null; rate: number }

/** A clip's fired/scored frames at `threshold` from the histogram, or the run's stored summary (at its own threshold) without one. */
function clipStats(c: ClipRow, threshold: number, hist?: ConfHist): ClipStats {
  const h = hist?.clips[String(c.pk)]
  if (h) {
    const from = Math.max(0, Math.round(threshold / hist.step) - Math.round(hist.lo / hist.step))
    let fired = 0
    for (let i = from; i < h.bins.length; i++) fired += h.bins[i]
    return { fired, scored: h.scored, rate: h.scored ? fired / h.scored : 0 }
  }
  const fired = c.summary.frames_with_detection ?? 0
  const scored = c.summary.frames_scored ?? null
  return { fired, scored, rate: c.summary.detection_frame_rate ?? (scored ? fired / scored : 0) }
}

/**
 * The run's clips, filtered and sorted. Filter state lives in the URL
 * (`cq`, `ck`, `cr`, `cs`) so it survives picking a clip and reloads.
 * "Negative that fired" is a false alarm, "positive and silent" a miss —
 * the two combinations worth a quick filter.
 */
function ClipList({ clips, active, onPick, conf }: { clips: ClipRow[]; active?: number; onPick: (pk: number) => void; conf: ConfControl | null }) {
  const [params, setParams] = useSearchParams()
  const query = params.get("cq") ?? ""
  const kind = (params.get("ck") ?? "all") as ClipKind
  const result = (params.get("cr") ?? "all") as ClipResult
  const sort = (params.get("cs") ?? "name") as ClipSort
  const set = (key: string, value: string, fallback: string) =>
    setParams((p) => { const n = new URLSearchParams(p); if (value && value !== fallback) n.set(key, value); else n.delete(key); return n }, { replace: true })

  const threshold = conf?.threshold ?? 0
  const hist = conf?.hist
  const stats = useMemo(() => new Map(clips.map((c) => [c.pk, clipStats(c, threshold, hist)])), [clips, threshold, hist])
  const fired = (c: ClipRow) => stats.get(c.pk)?.fired ?? 0
  const rate = (c: ClipRow) => stats.get(c.pk)?.rate ?? 0
  const scoredOf = (c: ClipRow) => stats.get(c.pk)?.scored ?? 0

  const shown = useMemo(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean)
    const out = clips.filter((c) => {
      if (words.length && !words.every((w) => c.name.toLowerCase().includes(w))) return false
      if (kind === "positive" && c.negative) return false
      if (kind === "negative" && !c.negative) return false
      if (result === "fired" && !(c.has_predictions && fired(c) > 0)) return false
      if (result === "silent" && !(c.has_predictions && fired(c) === 0)) return false
      if (result === "unscored" && c.has_predictions) return false
      return true
    })
    const byName = (a: ClipRow, b: ClipRow) => a.name.localeCompare(b.name, undefined, { numeric: true })
    // Unscored clips have no numbers to rank by; they always sink to the bottom.
    const scoredFirst = (a: ClipRow, b: ClipRow) => Number(b.has_predictions) - Number(a.has_predictions)
    const cmp: Record<ClipSort, (a: ClipRow, b: ClipRow) => number> = {
      name: byName,
      "rate-desc": (a, b) => scoredFirst(a, b) || rate(b) - rate(a) || byName(a, b),
      "rate-asc": (a, b) => scoredFirst(a, b) || rate(a) - rate(b) || byName(a, b),
      "fired-desc": (a, b) => scoredFirst(a, b) || fired(b) - fired(a) || byName(a, b),
      "scored-desc": (a, b) => scoredFirst(a, b) || scoredOf(b) - scoredOf(a) || byName(a, b),
    }
    return out.sort(cmp[sort] ?? byName)
  }, [clips, query, kind, result, sort, stats])

  const filtered = query || kind !== "all" || result !== "all"
  const selectCls = "h-7 min-w-0 flex-1 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12px]"
  const preset = (k: ClipKind, r: ClipResult) => setParams((p) => {
    const n = new URLSearchParams(p)
    if (k === "all") n.delete("ck"); else n.set("ck", k)
    if (r === "all") n.delete("cr"); else n.set("cr", r)
    return n
  }, { replace: true })

  return (
    <nav aria-label="Clips" className={cn(PANEL, "flex max-h-[78vh] shrink-0 flex-col lg:w-[280px]")}>
      <div className="flex flex-col gap-1.5 border-b border-graphite-800 px-3 py-2">
        <div className="flex items-center justify-between text-[11.5px] uppercase tracking-wide text-muted-foreground">
          <span>{filtered ? `${shown.length} of ${clips.length}` : clips.length} clip{clips.length === 1 ? "" : "s"}</span>
          {filtered && (
            <button type="button" className="normal-case tracking-normal underline-offset-2 hover:text-foreground hover:underline"
              onClick={() => setParams((p) => { const n = new URLSearchParams(p); for (const k of ["cq", "ck", "cr"]) n.delete(k); return n }, { replace: true })}>
              clear
            </button>
          )}
        </div>
        <input type="search" value={query} placeholder="Filter by name…" aria-label="Filter clips by name"
          onChange={(e) => set("cq", e.target.value, "")}
          className="h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px] outline-none focus-visible:ring-1 focus-visible:ring-fluoro" />
        <div className="flex gap-1.5">
          <select value={kind} onChange={(e) => set("ck", e.target.value, "all")} aria-label="Clip type" className={selectCls}>
            <option value="all">All types</option>
            <option value="positive">Positives</option>
            <option value="negative">Negatives</option>
          </select>
          <select value={result} onChange={(e) => set("cr", e.target.value, "all")} aria-label="Model result" className={selectCls}>
            <option value="all">Any result</option>
            <option value="fired">Fired</option>
            <option value="silent">Silent</option>
            <option value="unscored">Not scored</option>
          </select>
        </div>
        <div className="flex items-center gap-1.5">
          <select value={sort} onChange={(e) => set("cs", e.target.value, "name")} aria-label="Sort clips" className={selectCls}>
            {Object.entries(SORTS).map(([k, label]) => <option key={k} value={k}>Sort: {label}</option>)}
          </select>
        </div>
        {conf && (
          <div className="flex flex-col gap-0.5 text-[12px]">
            <label className="flex items-center gap-2">
              <span className="text-muted-foreground">Conf ≥</span>
              <input type="range" min={conf.lo} max={1} step={0.01} value={conf.threshold}
                onChange={(e) => conf.set(Number(e.target.value))} className="min-w-0 flex-1 accent-[var(--fluoro)]" aria-label="Confidence threshold for the clip list and boxes" />
              <span className="num w-9 text-right text-graphite-200">{conf.threshold.toFixed(2)}</span>
            </label>
            <span className="text-[11px] text-muted-foreground">
              {conf.error ? <span className="text-destructive">counts at the run's threshold — {conf.error}</span>
                : conf.loading ? "counting frames per clip…"
                : conf.threshold !== conf.def ? (
                  <button type="button" className="underline-offset-2 hover:text-foreground hover:underline" onClick={() => conf.set(conf.def)}>reset to {conf.def}</button>
                ) : "fired / silent and counts follow this"}
            </span>
          </div>
        )}
        <div className="flex flex-wrap gap-1.5 text-[11.5px]">
          {([["False alarms", "negative", "fired"], ["Misses", "positive", "silent"]] as const).map(([label, k, r]) => {
            const on = kind === k && result === r
            return (
              <button key={label} type="button" aria-pressed={on} onClick={() => (on ? preset("all", "all") : preset(k, r))}
                className={cn("rounded-[3px] border px-1.5 py-0.5", on ? "border-fluoro text-fluoro" : "border-graphite-700 text-muted-foreground hover:text-foreground")}>
                {label}
              </button>
            )
          })}
        </div>
      </div>
      <ul className="min-h-0 overflow-y-auto">
        {shown.length === 0 && <li className="px-3 py-3 text-[12.5px] text-muted-foreground">No clips match.</li>}
        {shown.map((c) => {
          const isActive = c.pk === active
          return (
            <li key={c.pk}>
              <button type="button" onClick={() => onPick(c.pk)} disabled={!c.has_predictions}
                aria-current={isActive ? "true" : undefined}
                className={cn("flex w-full flex-col items-start gap-0.5 border-l-2 px-3 py-2 text-left text-[12.5px] hover:bg-graphite-800 disabled:cursor-not-allowed disabled:opacity-50",
                  isActive ? "border-fluoro bg-graphite-800" : "border-transparent")}>
                <span className="w-full truncate text-graphite-100" title={c.name}>{c.name}</span>
                <span className="num text-[11.5px] text-muted-foreground">
                  {!c.has_predictions ? "no predictions" : (
                    <>
                      {fired(c)} / {stats.get(c.pk)?.scored ?? "—"} frames fired
                      {stats.get(c.pk)?.scored ? <span className="ml-1.5 text-graphite-300">{(rate(c) * 100).toFixed(rate(c) < 0.1 && rate(c) > 0 ? 1 : 0)}%</span> : null}
                    </>
                  )}
                  {c.negative && <span className="ml-2 text-tape">negative</span>}
                </span>
              </button>
            </li>
          )
        })}
      </ul>
    </nav>
  )
}

/** Where the model fired along the clip (and where the labels have boxes, when shown), with the playhead; click to seek. */
function DetectionStrip({ frames, frame, stride, hits, errors, gt, count, onSeek }: {
  frames: number; frame: number; stride: number; hits: number[]; errors: number[]; gt?: LabelSource
  count: (f: number) => number; onSeek: (f: number) => void
}) {
  const hover = useHover()
  const n = Math.max(1, frames)
  const gtFrames = useMemo(() => (gt ? Object.keys(gt.boxes).map(Number) : []), [gt])
  const at = (e: React.MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return Math.floor(n * Math.min(0.9999, Math.max(0, (e.clientX - r.left) / r.width)))
  }
  const tick = (f: number, fill: string, y: number, h: number, opacity = 0.8, span = 1) =>
    <rect key={`${fill}-${f}`} x={(1000 * f) / n} y={y} height={h} width={Math.max(1, (1000 * span) / n)} fill={fill} opacity={opacity} />
  return (
    <div>
      <div className="mb-1.5 flex flex-wrap gap-4 text-[11.5px] text-muted-foreground">
        <span className="flex items-center gap-1.5"><span aria-hidden className="h-2.5 w-3 bg-chart-1/80" />model fired</span>
        {gt && <span className="flex items-center gap-1.5"><span aria-hidden className="h-2.5 w-3 bg-chart-2/70" />labelled ({gt.name})</span>}
        {errors.length > 0 && <span className="flex items-center gap-1.5"><span aria-hidden className="h-2.5 w-3 bg-destructive" />model error</span>}
        <span className="ml-auto">click to seek</span>
      </div>
      <div role="slider" tabIndex={0} aria-label="Detections along the clip" aria-valuemin={0} aria-valuemax={n - 1} aria-valuenow={frame}
        className={cn("relative cursor-pointer rounded-[3px] bg-graphite-950 outline-none focus-visible:ring-2 focus-visible:ring-fluoro", gt ? "h-8" : "h-5")}
        onClick={(e) => onSeek(at(e))}
        onKeyDown={(e) => { if (e.key === "ArrowRight") onSeek(frame + 1); if (e.key === "ArrowLeft") onSeek(frame - 1) }}
        onMouseMove={(e) => { const f = at(e); const k = count(f); hover.show(e, <span className="num">frame {f} · {k ? `${k} box${k === 1 ? "" : "es"}` : "nothing"}</span>) }}
        onMouseLeave={hover.hide}>
        <svg viewBox="0 0 1000 10" preserveAspectRatio="none" className="absolute inset-0 size-full">
          {hits.map((f) => tick(f, "var(--chart-1)", 0, gt ? 5 : 10, 0.8, stride))}
          {errors.map((f) => tick(f, "var(--destructive)", 0, gt ? 5 : 10, 1, stride))}
          {gtFrames.map((f) => tick(f, "var(--chart-2)", 5.5, 4.5, 0.7))}
          <line x1={(1000 * frame) / n} x2={(1000 * frame) / n} y1={0} y2={10} stroke="var(--foreground)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
        </svg>
      </div>
    </div>
  )
}
