import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Link, useParams, useSearchParams } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { ArrowUpRight, Download, Flag, SquareDashed } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import { stamp } from "@/lib/format"
import { useNav } from "@/lib/nav"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { HoverLayer, useHover } from "@/components/visual/Hover"
import { resolveColor, seriesColor } from "@/pages/videos/veaApi"
import { Facts, Kbd, Missing, seekFrame, typing, VideoStage, type OverlayFrame, type StageHandle } from "./Player"
import { PANEL, resourceRoute, type InferencePlayCtx, type LabelSource, type VideoPlayCtx, type VlmPlayCtx } from "./mediaApi"

const ClassicLink = ({ href }: { href: string }) => (
  <Button variant="ghost" size="sm" asChild><a href={classicUrl(href)}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
)

function useCtx<T>(key: string, url: string) {
  return useQuery({ queryKey: [key, url], queryFn: () => api.get<T>(url), staleTime: 30_000 })
}

// ── Videos tab: the clip with its labels drawn over it ──────────────────────

/**
 * One clip from the Videos tab (classic `videos/video/play/`), with every
 * label set on disk drawn over it frame by frame, a strip of the labelled
 * frames to seek with, and frame-by-frame stepping.
 */
export function VideoPlay() {
  const { pk = "" } = useParams()
  const q = useCtx<VideoPlayCtx>("media-video-play", `/api/media/videos/${pk}/play`)
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  return <HoverLayer><VideoPlayPage ctx={q.data} /></HoverLayer>
}

function VideoPlayPage({ ctx }: { ctx: VideoPlayCtx }) {
  const { data: areas } = useNav()
  const [params, setParams] = useSearchParams()
  const sources = ctx.label_sources
  const picked = Math.max(0, sources.findIndex((s) => s.name === params.get("labels")))
  const source: LabelSource | undefined = sources[picked]
  const [show, setShow] = useState(true)
  const [frame, setFrame] = useState(0)
  const [duration, setDuration] = useState(0)
  const stage = useRef<StageHandle>(null)
  const fps = source?.fps || 25
  const frameCount = source?.frames || (duration ? Math.round(duration * fps) : 1)
  const colors = useMemo(() => (source?.classes ?? []).map((_, i) => resolveColor(seriesColor(i))), [source])

  const overlay = useCallback((f: OverlayFrame) => {
    if (!source || !show) return
    const boxes = source.boxes[String(Math.max(0, Math.floor(f.time * fps + 1e-3)))] ?? []
    const { g } = f
    g.font = "12px 'JetBrains Mono', monospace"
    g.lineWidth = 2
    for (const [label, x, y, bw, bh, tags] of boxes) {
      const color = colors[source.classes.indexOf(label)] ?? colors[0] ?? "#ccc"
      const x0 = f.ox + x * f.vw, y0 = f.oy + y * f.vh
      g.strokeStyle = color
      g.strokeRect(x0, y0, bw * f.vw, bh * f.vh)
      const text = tags ? `${label} · ${tags}` : label
      const tw = g.measureText(text).width + 8
      const ly = y0 > 18 ? y0 - 18 : y0
      g.fillStyle = "rgba(0,0,0,0.72)"
      g.fillRect(x0, ly, tw, 17)
      g.fillStyle = color
      g.fillRect(x0, ly, 3, 17)
      g.fillStyle = "#fff"
      g.fillText(text, x0 + 6, ly + 13)
    }
  }, [source, show, fps, colors])

  useEffect(() => { stage.current?.redraw() }, [overlay])

  const go = useCallback((f: number) => {
    const v = stage.current?.video
    if (v) seekFrame(v, f, fps, frameCount)
  }, [fps, frameCount])

  useEffect(() => {
    if (!source) return
    const onKey = (e: KeyboardEvent) => {
      if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return
      if (e.key === "," || e.key === ".") {
        stage.current?.video?.pause()
        go(frame + (e.key === "," ? -1 : 1))
        e.preventDefault()
      } else if (e.key === "l" || e.key === "L") {
        setShow((s) => !s)
        e.preventDefault()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [source, frame, go])

  const boxesNow = source?.boxes[String(frame)]?.length ?? 0
  const list = resourceRoute(areas, "videos.video", "video")

  return (
    <>
      <PageHeader
        title={ctx.name}
        crumbs={[{ label: "Video", to: "/video" }, { label: "Videos", to: list }, { label: ctx.name, to: resourceRoute(areas, "videos.video", "video", ctx.pk) }, { label: "Play" }]}
        meta={
          <>
            {ctx.filename && <span className="num">{ctx.filename}</span>}
            {ctx.negative && <span className="text-tape">negative clip</span>}
            {ctx.source_url && <a href={ctx.source_url} target="_blank" rel="noopener noreferrer" className="hover:text-foreground">source <ArrowUpRight className="inline size-3" /></a>}
            <StatusBadge status={ctx.status} detail={ctx.status_display} />
          </>
        }
        actions={
          <>
            <ClassicLink href={ctx.urls.classic} />
            <Button size="sm" variant="outline" asChild><Link to={`/video-segments/${ctx.pk}`}><Flag className="size-3.5" />Mark incidents</Link></Button>
            <Button size="sm" variant="outline" asChild><Link to={`/video-boxes/${ctx.pk}`}><SquareDashed className="size-3.5" />Label boxes</Link></Button>
          </>
        }
      />
      {!ctx.exists ? (
        <Missing>
          No file on disk for <strong>{ctx.name}</strong> (status: {ctx.status_display}).{ctx.last_error && <> {ctx.last_error}</>}
        </Missing>
      ) : (
        <div className="flex max-w-[1100px] flex-col gap-3">
          <VideoStage ref={stage} src={classicUrl(ctx.urls.stream)} autoPlay label={`Video ${ctx.name}`}
            overlay={source ? overlay : undefined}
            onTime={(t) => {
              const f = Math.max(0, Math.floor(t * fps + 1e-3))
              setFrame((p) => (p === f ? p : f))
              const d = stage.current?.video?.duration
              if (d && Number.isFinite(d)) setDuration((p) => (p === d ? p : d))
            }} />
          {source ? (
            <div className={cn(PANEL, "px-3.5 py-3")}>
              <LabelStrip source={source} frames={frameCount} frame={frame} onSeek={go} />
              <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2 text-[12.5px]">
                <label className="flex items-center gap-2">
                  <input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} className="accent-[var(--fluoro)]" />
                  Show label boxes <Kbd>L</Kbd>
                </label>
                <label className="flex items-center gap-2">
                  <span className="text-muted-foreground">Labels</span>
                  <select value={picked} onChange={(e) => setParams((p) => { const n = new URLSearchParams(p); n.set("labels", sources[Number(e.target.value)].name); return n }, { replace: true })}
                    className="h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]">
                    {sources.map((s, i) => <option key={s.name} value={i}>{s.name}</option>)}
                  </select>
                </label>
                <span className="num min-w-[190px] text-graphite-200">
                  frame {frame}{source.frames ? ` / ${source.frames - 1}` : ""} · {boxesNow ? `${boxesNow} box${boxesNow === 1 ? "" : "es"}` : "no box"}
                </span>
                <span className="text-muted-foreground"><Kbd>,</Kbd> / <Kbd>.</Kbd> one frame back / forward</span>
                {source.classes.length > 0 && (
                  <span className="ml-auto flex flex-wrap items-center gap-x-3 gap-y-1 text-muted-foreground">
                    {source.classes.map((c, i) => (
                      <span key={c} className="flex items-center gap-1.5"><span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: seriesColor(i) }} />{c}</span>
                    ))}
                  </span>
                )}
              </div>
            </div>
          ) : (
            <p className="text-[12.5px] text-muted-foreground">No labels on disk for this clip. Sync a video annotation project to see its boxes here.</p>
          )}
        </div>
      )}
    </>
  )
}

/** Runs of labelled frames along the clip, with the playhead; click to seek. */
function LabelStrip({ source, frames, frame, onSeek }: { source: LabelSource; frames: number; frame: number; onSeek: (f: number) => void }) {
  const hover = useHover()
  const runs = useMemo(() => {
    const out: [number, number][] = []
    const fs = Object.keys(source.boxes).map(Number).sort((a, b) => a - b)
    let start: number | null = null, prev = 0
    for (const f of [...fs, Infinity]) {
      if (start !== null && f !== prev + 1) { out.push([start, prev + 1]); start = null }
      if (start === null) start = f
      prev = f
    }
    return out
  }, [source])
  const n = Math.max(1, frames)
  const at = (e: React.MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    return Math.floor(n * Math.min(0.9999, Math.max(0, (e.clientX - r.left) / r.width)))
  }
  return (
    <div>
      <div className="mb-1.5 flex gap-4 text-[11.5px] text-muted-foreground">
        <span className="flex items-center gap-1.5"><span aria-hidden className="h-2.5 w-3 bg-chart-2/70" />frames with a labelled box</span>
        <span className="ml-auto">click to seek</span>
      </div>
      <div role="slider" tabIndex={0} aria-label="Labelled frames" aria-valuemin={0} aria-valuemax={n - 1} aria-valuenow={frame}
        className="relative h-5 cursor-pointer rounded-[3px] bg-graphite-950 outline-none focus-visible:ring-2 focus-visible:ring-fluoro"
        onClick={(e) => onSeek(at(e))}
        onKeyDown={(e) => { if (e.key === "ArrowRight") onSeek(frame + 1); if (e.key === "ArrowLeft") onSeek(frame - 1) }}
        onMouseMove={(e) => { const f = at(e); const k = source.boxes[String(f)]?.length ?? 0; hover.show(e, <span className="num">frame {f} · {k ? `${k} box${k === 1 ? "" : "es"}` : "no box"}</span>) }}
        onMouseLeave={hover.hide}>
        <svg viewBox="0 0 1000 10" preserveAspectRatio="none" className="absolute inset-0 size-full">
          {runs.map(([a, b]) => <rect key={a} x={(1000 * a) / n} y={0} height={10} width={Math.max(1, (1000 * (b - a)) / n)} fill="var(--chart-2)" opacity={0.7} />)}
          <line x1={(1000 * frame) / n} x2={(1000 * frame) / n} y1={0} y2={10} stroke="var(--foreground)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
        </svg>
      </div>
    </div>
  )
}

// ── Inferred / marketing videos: the annotated output ───────────────────────

/** An inference job's annotated output (classic `videos/inferencejob/play/` and `videos/marketingvideo/play/`). */
export function InferencePlay() {
  const { pk = "" } = useParams()
  const { data: areas } = useNav()
  const q = useCtx<InferencePlayCtx>("media-inference-play", `/api/media/inference/${pk}/play`)
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const ctx = q.data
  const listLabel = ctx.marketing ? "Marketing videos" : "Inference jobs"
  const stream = classicUrl(ctx.urls.stream)
  return (
    <>
      <PageHeader
        title={`Inferred: ${ctx.video.name}`}
        crumbs={[{ label: "Video", to: "/video" }, { label: listLabel, to: resourceRoute(areas, ctx.resource, "video") }, { label: `#${ctx.pk}`, to: resourceRoute(areas, ctx.resource, "video", ctx.pk) }, { label: "Play" }]}
        meta={
          <>
            <span>model <span className="text-graphite-200">{ctx.model_label}</span> <span className="num">[{ctx.pipeline}]</span></span>
            <span><span className="num text-graphite-200">{ctx.frames_processed ?? "—"}/{ctx.frames_total ?? "—"}</span> frames inferred</span>
            {ctx.marketing && <span className="text-tape">marketing render</span>}
            <StatusBadge status={ctx.status} detail={ctx.status_display} />
          </>
        }
        actions={
          <>
            <ClassicLink href={ctx.urls.classic} />
            <Button size="sm" variant="outline" asChild><Link to={`/play/video/${ctx.video.pk}`}>Source clip</Link></Button>
            {ctx.exists && (
              // Same-origin, so the browser saves the file instead of navigating to it.
              <Button size="sm" asChild><a href={stream} download={ctx.output_filename}><Download className="size-3.5" />Download</a></Button>
            )}
          </>
        }
      />
      {!ctx.exists ? (
        <Missing>No output file on disk for this job (status: {ctx.status_display}).{ctx.last_error && <> {ctx.last_error}</>}</Missing>
      ) : (
        <div className="flex max-w-[1100px] flex-col gap-3">
          <VideoStage src={stream} autoPlay label={`Inferred video of ${ctx.video.name}`} />
          <Facts items={[
            { label: "Clip", value: ctx.video.name },
            { label: "Model", value: ctx.model_label },
            { label: "Pipeline", value: <span className="num">{ctx.pipeline}</span> },
            { label: "Confidence ≥", value: <span className="num">{ctx.score_threshold}</span> },
            { label: "Frames", value: <span className="num">{ctx.frames_processed ?? "—"} / {ctx.frames_total ?? "—"}</span> },
            { label: "File", value: <span className="num">{ctx.output_filename || "—"}</span> },
          ]} />
        </div>
      )}
    </>
  )
}

// ── VLM videos ──────────────────────────────────────────────────────────────

/** A VLM tab clip (classic `vlm/vlmvideo/play/`), with its past runs. */
export function VlmPlay() {
  const { pk = "" } = useParams()
  const { data: areas } = useNav()
  const q = useCtx<VlmPlayCtx>("media-vlm-play", `/api/media/vlm/${pk}/play`)
  if (q.error) return <ErrorPanel message={(q.error as Error).message} />
  if (!q.data) return <TableSkeleton />
  const ctx = q.data
  const list = resourceRoute(areas, "vlm.vlmvideo", "more")
  return (
    <>
      <PageHeader
        title={ctx.name}
        crumbs={[{ label: "VLM videos", to: list }, { label: ctx.name, to: resourceRoute(areas, "vlm.vlmvideo", "more", ctx.pk) }, { label: "Play" }]}
        meta={
          <>
            {ctx.filename && <span className="num">{ctx.filename}</span>}
            {ctx.source_fps != null && <span className="num">{ctx.source_fps.toFixed(3)} fps</span>}
            {ctx.width != null && <span className="num">{ctx.width}×{ctx.height}</span>}
            {ctx.source_url && <a href={ctx.source_url} target="_blank" rel="noopener noreferrer" className="hover:text-foreground">source <ArrowUpRight className="inline size-3" /></a>}
            <StatusBadge status={ctx.status} detail={ctx.status_display} />
          </>
        }
        actions={<ClassicLink href={ctx.urls.classic} />}
      />
      <div className="flex max-w-[1100px] flex-col gap-3">
        {ctx.exists ? <VideoStage src={classicUrl(ctx.urls.stream)} label={`Video ${ctx.name}`} /> : <Missing>No file on disk for this video yet.</Missing>}
        {ctx.last_error && <Missing>{ctx.last_error}</Missing>}
        <section aria-label="Past runs">
          <h2 className="label mb-2 text-[15px] font-bold uppercase tracking-[0.04em]">Past runs <span className="num ml-1 font-normal text-muted-foreground">{ctx.runs.length}</span></h2>
          {!ctx.runs.length ? (
            <p className="text-[12.5px] text-muted-foreground">No runs yet. Use the "Run VLM Inference…" action on the VLM videos list.</p>
          ) : (
            <ul className={cn(PANEL, "divide-y divide-graphite-850")}>
              {ctx.runs.map((r) => (
                <li key={r.pk}>
                  <a href={classicUrl(r.url)} className="flex flex-wrap items-center gap-x-4 gap-y-1 px-4 py-2.5 text-[13.5px] hover:bg-graphite-850">
                    <span className="text-foreground">{r.model} <span className="num text-muted-foreground">@ {r.fps} fps</span></span>
                    <StatusBadge status={r.status} />
                    <span className="num text-graphite-200">{r.alerts} alert{r.alerts === 1 ? "" : "s"}</span>
                    <span className="num ml-auto text-muted-foreground">{stamp(r.created_at)}</span>
                    <ArrowUpRight aria-hidden className="size-3.5 text-muted-foreground" />
                  </a>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </>
  )
}
