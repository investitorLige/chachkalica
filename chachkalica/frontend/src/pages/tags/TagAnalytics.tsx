import { useEffect, useId, useMemo, useRef, useState } from "react"
import { Link, useSearchParams } from "react-router"
import { useQuery, keepPreviousData } from "@tanstack/react-query"
import { toast } from "sonner"
import { Area, CartesianGrid, ComposedChart, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts"
import { ArrowUpRight, Images } from "lucide-react"
import { api } from "@/lib/api"
import { num } from "@/lib/format"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { ScrollFade } from "@/components/data/ScrollFade"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { HoverLayer, useHover } from "@/components/visual/Hover"
import { DragBand, fitY, niceTicks, svgPoint, tickFmt, useSpanZoom, ZoomFrame } from "@/components/visual/zoom"
import { useRechartsZoom } from "@/components/visual/zoomRecharts"
import { seq, seqInk } from "@/components/visual/scales"
import { Gallery, type Selector } from "./Gallery"
import { SourcePicker } from "./SourcePicker"
import { ScopeBar } from "./ScopeBar"
import { GlossaryProvider, Term } from "./Term"
import { fmtX, taData, taUrl, type Confidence, type Cross, type Curve, type Scorecard, type TaContext } from "./taApi"

const SMALL = 30
const AX = { fill: "var(--graphite-400)", fontSize: 11, fontFamily: "JetBrains Mono" }

export function TagAnalytics() {
  const [params, setParams] = useSearchParams()
  // The eval and its slice; switching these is a different page, not a rescore.
  const base = useMemo(() => {
    const p = new URLSearchParams()
    for (const k of ["kind", "eval", "source", "hide", "scope", "scope_frames"]) if (params.get(k)) p.set(k, params.get(k)!)
    return p.toString()
  }, [params])
  // ``iou`` rides on every classic endpoint's query (the server rescores the
  // match table at it); ``threshold`` is passed per call.
  const iouParam = params.get("iou") ?? ""
  const query = iouParam ? `${base}&iou=${encodeURIComponent(iouParam)}` : base
  const thrParam = params.get("threshold") ?? ""
  const threshold = thrParam && Number.isFinite(Number(thrParam)) ? Number(thrParam) : undefined
  const ctx = useQuery({
    queryKey: ["ta-context", base, iouParam, thrParam, `${params.get("kind")}:${params.get("eval")}`],
    queryFn: () => api.get<TaContext>(`/api/tag-analytics?${query}${threshold != null ? `&threshold=${threshold}` : ""}`),
    staleTime: 60_000,
    // Moving a slider or narrowing the section keeps the page up while it
    // rescores; another eval does not.
    placeholderData: (prev, prevQuery) => (prevQuery?.queryKey[4] === `${params.get("kind")}:${params.get("eval")}` ? prev : undefined),
  })
  const setScoring = (iou: number | null, thr: number | null) => setParams((cur) => {
    const n = new URLSearchParams(cur)
    if (iou == null) n.delete("iou"); else n.set("iou", String(iou))
    if (thr == null) n.delete("threshold"); else n.set("threshold", String(thr))
    return n
  }, { replace: true })
  const [gallery, setGallery] = useState<{ at: string; selector: Selector } | null>(null)
  const show = (at: string, selector: Selector) => {
    setGallery({ at, selector })
    requestAnimationFrame(() => document.getElementById(`gallery-${at}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" }))
  }
  const galleryAt = (at: string) =>
    gallery?.at === at ? (
      <div id={`gallery-${at}`} className="mt-3">
        <Gallery query={query} selector={gallery.selector} threshold={threshold} onClose={() => setGallery(null)} />
      </div>
    ) : <div id={`gallery-${at}`} />

  if (!params.get("eval")) return <ErrorPanel message="Open Tag analytics from an eval: Evals → an eval → Tag analytics." />
  if (ctx.error) return <ErrorPanel message={(ctx.error as Error).message} />
  if (ctx.isLoading || !ctx.data) return <TableSkeleton />
  const c = ctx.data
  const evalPk = params.get("kind") === "pipeline" ? `pe-${params.get("eval")}` : `be-${params.get("eval")}`

  return (
    <HoverLayer>
     <GlossaryProvider glossary={c.tag_glossary}>
      <PageHeader
        title="Tag analytics"
        crumbs={[{ label: "Evals", to: "/evals" }, { label: c.title, to: `/evals/eval_pipelines.combinedeval/${evalPk}` }]}
        meta={<><span>{c.is_video ? "video test set" : "dataset"} <span className="text-graphite-200">{c.dataset}</span></span>{c.report && <span>eval scored at confidence <span className="num text-graphite-200">{c.report.score_threshold}</span>, IoU <span className="num text-graphite-200">{c.report.default_iou ?? 0.5}</span></span>}</>}
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={c.classic}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            <Button size="sm" asChild>
              <Link to={`/drivers?${c.query}`}>What drives errors</Link>
            </Button>
          </>
        }
      />

      <SourcePicker current={c.source} choices={c.source_choices} onPick={() => setGallery(null)} />
      <ScopeBar scope={c.scope} onChange={() => setGallery(null)} />


      {c.fatal ? (
        <div role="alert" className="rounded-md border border-state-warn/40 bg-state-warn/5 px-4 py-3 text-[13.5px]">
          <p className="font-medium text-state-warn">No tag data for this eval yet.</p>
          <p className="mt-1 text-graphite-200">{c.fatal}</p>
          <p className="mt-2 text-muted-foreground">Select the eval in <Link to="/evals/eval_pipelines.combinedeval" className="underline underline-offset-4">All evals</Link> and run <em>Build tag analytics data</em> from Act on.</p>
        </div>
      ) : (
        <div className={cn("flex flex-col gap-6 transition-opacity", ctx.isPlaceholderData && "opacity-70")}>
          <ScoringBar report={c.report!} busy={ctx.isFetching} onChange={setScoring} />
          <Sources ctx={c} query={query} onMeasured={() => ctx.refetch()} />
          <Whole ctx={c} query={query} threshold={threshold} onImages={() => show("whole", { title: "Every frame", params: { clauses: "[]" } })} />
          {galleryAt("whole")}
          <Landscape ctx={c} query={query} threshold={threshold} onPick={(sel) => show("landscape", sel)} />
          {galleryAt("landscape")}
          <Measured ctx={c} query={query} threshold={threshold} onPick={(sel) => show("measured", sel)} />
          {galleryAt("measured")}
          <Named ctx={c} onPick={(sel) => show("named", sel)} />
          {galleryAt("named")}
          <CrossTab ctx={c} query={query} threshold={threshold} onPick={(sel) => show("cross", sel)} />
          {galleryAt("cross")}
          <p className="text-[12.5px] text-muted-foreground">
            Partial detections, people, test sets, custom slices and VLM review are on the <a href={c.classic} className="text-graphite-200 underline underline-offset-4">classic page</a> for now.
          </p>
        </div>
      )}
     </GlossaryProvider>
    </HoverLayer>
  )
}

const MIN_IOU = 0.05, MAX_IOU = 0.95

/**
 * The match rule every number on the page is scored at: the IoU a prediction
 * needs to claim a box, and the confidence it needs to count. Both live in the
 * URL, so a view is a link; the server rescores the stored match table, so
 * nothing is re-run.
 */
function ScoringBar({ report, busy, onChange }: { report: NonNullable<TaContext["report"]>; busy: boolean; onChange: (iou: number | null, threshold: number | null) => void }) {
  const evalIou = report.default_iou ?? 0.5
  const evalT = report.score_threshold
  const committed = { iou: report.match_iou ?? evalIou, t: report.score_cut ?? evalT }
  const [iou, setIou] = useState(committed.iou)
  const [t, setT] = useState(committed.t)
  const dirty = useRef(false)
  // Follow the URL (back button, reset) unless the reader is mid-drag.
  useEffect(() => { if (!dirty.current) { setIou(committed.iou); setT(committed.t) } }, [committed.iou, committed.t])
  useEffect(() => {
    if (!dirty.current) return
    const h = setTimeout(() => {
      dirty.current = false
      const sameIou = Math.abs(iou - evalIou) < 1e-9, sameT = Math.abs(t - evalT) < 1e-9
      onChange(sameIou ? null : Number(iou.toFixed(2)), sameT ? null : Number(t.toFixed(3)))
    }, 300)
    return () => clearTimeout(h)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [iou, t])
  const move = (fn: () => void) => { dirty.current = true; fn() }
  const lowestTrained = Math.min(...(report.iou_thresholds?.length ? report.iou_thresholds : [evalIou]))
  const atEval = Math.abs(iou - evalIou) < 1e-9 && Math.abs(t - evalT) < 1e-9
  const slider = "h-1.5 w-full min-w-28 cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]"
  return (
    <div className="sticky top-[88px] z-10 -mx-1 flex flex-wrap items-center gap-x-6 gap-y-2 rounded-md border border-graphite-800 bg-graphite-900/95 px-3 py-2.5 text-[12px] text-muted-foreground backdrop-blur-sm">
      <span className="label text-[13px] font-bold uppercase tracking-[0.05em] text-foreground">Scored at</span>
      <label className="flex min-w-56 flex-1 items-center gap-3">
        <span className="label font-bold uppercase tracking-[0.05em]" title="How much a prediction must overlap a labelled box to count as finding it">IoU</span>
        <input type="range" min={MIN_IOU} max={MAX_IOU} step={0.05} value={iou} onChange={(e) => move(() => setIou(Number(e.target.value)))} className={slider} aria-label="Match IoU" />
        <span className={cn("num w-10 text-[13px]", Math.abs(iou - evalIou) < 1e-9 ? "text-foreground" : "text-fluoro")}>{iou.toFixed(2)}</span>
      </label>
      <label className="flex min-w-56 flex-1 items-center gap-3">
        <span className="label font-bold uppercase tracking-[0.05em]" title="The confidence a prediction needs to count">Confidence</span>
        <input type="range" min={report.score_floor} max={1} step={0.005} value={t} onChange={(e) => move(() => setT(Number(e.target.value)))} className={slider} aria-label="Confidence threshold" />
        <span className={cn("num w-12 text-[13px]", Math.abs(t - evalT) < 1e-9 ? "text-foreground" : "text-fluoro")}>{t.toFixed(3)}</span>
      </label>
      <span className="flex items-center gap-3">
        {busy && <span className="num text-graphite-200">rescoring…</span>}
        {!atEval && <button onClick={() => { dirty.current = false; setIou(evalIou); setT(evalT); onChange(null, null) }} className="text-graphite-200 underline underline-offset-4">Back to the eval&apos;s rule</button>}
      </span>
      {(iou < lowestTrained - 1e-9 || Math.abs(t - evalT) > 1e-9) && (
        <p className="basis-full text-[11.5px]">
          {iou < lowestTrained - 1e-9 && <>Below IoU {lowestTrained} the trainer never matched; this is a what-if over the stored overlaps. </>}
          {Math.abs(t - evalT) > 1e-9 && <>mAP integrates over every confidence, so it moves with IoU only; precision, recall, F1 and the counts move with both.</>}
        </p>
      )}
    </div>
  )
}

function Section({ title, note, aside, children }: { title: string; note?: React.ReactNode; aside?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section aria-label={title}>
      <div className="mb-2.5 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="label text-[17px] font-bold uppercase tracking-[0.03em]">{title}</h2>
        {note && <span className="text-[12.5px] text-muted-foreground">{note}</span>}
        {aside && <span className="ml-auto">{aside}</span>}
      </div>
      {children}
    </section>
  )
}

function Sources({ ctx, query, onMeasured }: { ctx: TaContext; query: string; onMeasured: () => void }) {
  const [busy, setBusy] = useState<string | null>(null)
  async function measure(kind: string | null) {
    setBusy(kind ?? "image")
    const body = new URLSearchParams()
    const m = document.cookie.match(/(?:^|;\s*)chackalica_csrftoken=([^;]+)/)
    body.set("csrfmiddlewaretoken", m ? decodeURIComponent(m[1]) : "")
    if (kind) body.set("measure_kind", kind)
    try {
      // The classic endpoint answers with a redirect and a flash message; following it is enough.
      await fetch(taUrl("measure/", query), { method: "POST", body, credentials: "same-origin", redirect: "manual" })
      toast.success(kind === "box" ? "Box measures queued on the trainer." : kind === "local" ? "Local quality measuring queued." : kind === "video" ? "Frame and box measuring queued on the worker." : "Image measuring queued.")
      onMeasured()
    } catch (e) {
      toast.error((e as Error).message)
    } finally {
      setBusy(null)
    }
  }
  const sources = ctx.sources ?? []
  return (
    <div className="flex flex-wrap gap-1.5">
      {sources.map((s) => {
        const action =
          (s.key === "box_measures" && s.state !== "ok") || (s.key === "persons" && s.cause === "measures") ? "box"
            : s.key === "local_quality" && s.can_measure ? "local"
            : (s.key === "video_measures" || s.key === "video_local_quality") && s.can_measure ? "video"
            : s.key === "measures" && s.state !== "ok" ? "" : null
        return (
          <div key={s.key} title={s.detail} className="flex items-center gap-2 rounded-[4px] bg-graphite-900 px-2.5 py-1.5 text-[12.5px]">
            <span className={cn("size-2 rounded-full", s.state === "ok" ? "bg-state-ok" : s.state === "partial" ? "bg-state-warn" : "bg-state-err")} aria-hidden />
            <span className="text-graphite-200">{s.label}</span>
            {action !== null && (
              <button onClick={() => measure(action || null)} disabled={busy !== null}
                className="ml-1 rounded-[3px] bg-graphite-800 px-1.5 py-0.5 text-[11.5px] hover:bg-graphite-700 disabled:opacity-50">
                {busy === (action || "image") ? "Queuing…" : s.state === "ok" ? "Re-measure" : "Measure now"}
              </button>
            )}
          </div>
        )
      })}
    </div>
  )
}

const CONF: ChartConfig = {
  precision: { label: "Precision", color: "var(--chart-2)" },
  recall: { label: "Recall", color: "var(--chart-3)" },
  f1: { label: "F1", color: "var(--chart-1)" },
}

function Whole({ ctx, query, threshold, onImages }: { ctx: TaContext; query: string; threshold?: number; onImages: () => void }) {
  const o = ctx.report!.overall
  const ap = ctx.report!.ap_label ?? "mAP50"
  const conf = useQuery({ queryKey: ["ta-conf", query], placeholderData: keepPreviousData, queryFn: () => taData<Confidence>(query, { mode: "confidence" }), staleTime: 300_000 })
  const rows = useMemo(() => conf.data ? conf.data.thresholds.map((t, i) => ({ t, precision: conf.data!.overall.precision[i], recall: conf.data!.overall.recall[i], f1: conf.data!.overall.f1[i] })) : [], [conf.data])
  const zoom = useRechartsZoom(rows, { x: "t", y: ["precision", "recall", "f1"], yBounds: [0, 1] })
  return (
    <Section title="Whole dataset" aside={<Button size="sm" variant="outline" onClick={onImages}><Images className="size-3.5" /> Show the frames</Button>}>
      <dl className="mb-3 grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-4 xl:grid-cols-7">
        {[[ap, o.map50, true], ["mAP50-95", o.map50_95, true], ["precision", o.precision, true], ["recall", o.recall, true], ["F1", o.f1, true], ["images", o.images, false], ["gt boxes", o.gt, false]].map(([l, v, r]) => (
          <div key={l as string} className="bg-graphite-900 px-4 py-3">
            <dt className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{l as string}</dt>
            <dd className="num mt-0.5 text-[20px]">{num(v)}</dd>
            {r && typeof v === "number" && <span aria-hidden className="mt-1.5 block h-1 rounded-full bg-graphite-800"><span className="block h-full rounded-full bg-fluoro" style={{ width: `${v * 100}%` }} /></span>}
          </div>
        ))}
      </dl>
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-3">
          <figcaption className="mb-1 flex flex-wrap items-baseline gap-3 px-1">
            <span className="label text-[13px] font-bold uppercase tracking-[0.05em]">Across confidence</span>
            {conf.data?.best && (
              <span className="text-[12px] text-muted-foreground">F1 peaks at <span className="num text-graphite-200">{conf.data.best.f1.toFixed(3)}</span> at <span className="num text-graphite-200">{conf.data.best.threshold.toFixed(2)}</span>; the eval runs at <span className="num text-graphite-200">{conf.data.score_threshold}</span></span>
            )}
            <Legend config={CONF} />
          </figcaption>
          {conf.isLoading ? <Skeleton className="h-52" /> : (
            <ZoomFrame zoomed={zoom.zoomed} onReset={zoom.reset}>
            <ChartContainer config={CONF} className="aspect-auto h-52 w-full">
              <LineChart data={zoom.view} margin={{ top: 6, right: 10, bottom: 0, left: 0 }} {...zoom.chartProps}>
                <CartesianGrid vertical={false} stroke="var(--graphite-800)" />
                <XAxis dataKey="t" type="number" domain={zoom.xDomain ?? [0, 1]} tickLine={false} axisLine={false} tick={AX} tickFormatter={zoom.xDomain ? tickFmt(zoom.xDomain[1] - zoom.xDomain[0], 1) : (v: number) => v.toFixed(1)} />
                <YAxis domain={zoom.yDomain ?? [0, 1]} tickLine={false} axisLine={false} width={44} allowDataOverflow={zoom.zoomed} tick={AX} tickFormatter={zoom.yDomain ? tickFmt(zoom.yDomain[1] - zoom.yDomain[0]) : (v: number) => v.toFixed(2)} />
                <ChartTooltip content={<ChartTooltipContent labelFormatter={(_, p) => `Confidence ${Number(p?.[0]?.payload?.t ?? 0).toFixed(2)}`} />} />
                {conf.data && <ReferenceLine x={conf.data.score_threshold} stroke="var(--tape)" strokeWidth={2} label={{ value: "eval", position: "insideTopLeft", fill: "var(--tape)", fontSize: 11 }} />}
                {threshold != null && <ReferenceLine x={threshold} stroke="var(--fluoro)" strokeWidth={2} strokeDasharray="4 3" label={{ value: "slider", position: "insideTopRight", fill: "var(--fluoro)", fontSize: 11 }} />}
                {Object.keys(CONF).map((k) => <Line key={k} dataKey={k} type="monotone" stroke={`var(--color-${k})`} strokeWidth={2} dot={false} isAnimationActive={false} />)}
                {zoom.area}
              </LineChart>
            </ChartContainer>
            </ZoomFrame>
          )}
        </figure>
        <PRCurves conf={conf.data} />
      </div>
    </Section>
  )
}

function Legend({ config }: { config: ChartConfig }) {
  return (
    <span className="ml-auto flex gap-3">
      {Object.entries(config).map(([k, v]) => (
        <span key={k} className="flex items-center gap-1.5 text-[12px] text-muted-foreground"><span aria-hidden className="h-0.5 w-3 rounded-full" style={{ background: v.color }} />{v.label}</span>
      ))}
    </span>
  )
}

const CLASS_COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)"]

function PRCurves({ conf }: { conf?: Confidence }) {
  const classes = (conf?.per_class ?? []).slice(0, 4)
  const zoom = useSpanZoom()
  const W = 300, H = 200, P = 28
  const [x0, x1] = zoom.span ?? [0, 1]
  const [y0, y1] = (zoom.span && fitY(classes.flatMap((c) => c.pr.precision.filter((_, j) => c.pr.recall[j] >= x0 && c.pr.recall[j] <= x1)), [0, 1])) || [0, 1]
  const x = (r: number) => P + ((r - x0) / (x1 - x0 || 1)) * (W - P - 8)
  const y = (p: number) => 8 + (1 - (p - y0) / (y1 - y0 || 1)) * (H - P - 8)
  const inv = (px: number) => Math.min(x1, Math.max(x0, x0 + ((px - P) / (W - P - 8)) * (x1 - x0)))
  const xf = tickFmt(x1 - x0), yf = tickFmt(y1 - y0)
  const yTicks = zoom.span ? niceTicks(y0, y1, 4).ticks : [0, 0.25, 0.5, 0.75, 1]
  const xTicks = zoom.span ? niceTicks(x0, x1, 4).ticks : [0, 0.25, 0.5, 0.75, 1]
  const clip = `pr-clip-${useId().replace(/:/g, "")}`
  return (
    <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-3">
      <figcaption className="mb-1 flex flex-wrap items-baseline gap-3 px-1">
        <span className="label text-[13px] font-bold uppercase tracking-[0.05em]">Precision–recall per class</span>
        <span className="ml-auto flex flex-wrap gap-3">
          {classes.map((c, i) => <span key={c.class_id} className="flex items-center gap-1.5 text-[12px] text-muted-foreground"><span className="h-0.5 w-3 rounded-full" style={{ background: CLASS_COLORS[i] }} />{c.class_name} <span className="num">{num(c.ap50)}</span></span>)}
        </span>
      </figcaption>
      {!conf ? <Skeleton className="h-52" /> : (
        <ZoomFrame zoomed={zoom.span != null} onReset={zoom.reset}>
        <svg viewBox={`0 0 ${W} ${H}`} className="h-52 w-full cursor-crosshair" role="img" aria-label="Precision against recall for each class"
          onMouseDown={(e) => zoom.down(inv(svgPoint(e).x), e.clientX)}
          onMouseMove={(e) => zoom.dragging && zoom.move(inv(svgPoint(e).x), e.clientX)}
          onMouseUp={zoom.up} onMouseLeave={zoom.cancel}>
          <defs><clipPath id={clip}><rect x={P} y={2} width={W - P - 6} height={H - P - 2} /></clipPath></defs>
          {yTicks.map((ty) => (
            <g key={`y${ty}`}>
              <line x1={P} x2={W - 8} y1={y(ty)} y2={y(ty)} stroke="var(--graphite-800)" />
              <text x={P - 4} y={y(ty) + 3} textAnchor="end" fontSize="9" fill="var(--graphite-400)" fontFamily="JetBrains Mono">{yf(ty)}</text>
            </g>
          ))}
          {xTicks.map((tx) => <text key={`x${tx}`} x={x(tx)} y={H - 10} textAnchor="middle" fontSize="9" fill="var(--graphite-400)" fontFamily="JetBrains Mono">{xf(tx)}</text>)}
          <text x={W - 8} y={H - 1} textAnchor="end" fontSize="9" fill="var(--graphite-400)">recall →</text>
          <g clipPath={`url(#${clip})`}>
            {classes.map((c, i) => (
              <g key={c.class_id}>
                <polyline fill="none" stroke={CLASS_COLORS[i]} strokeWidth="2" strokeLinejoin="round"
                  points={c.pr.recall.map((r, j) => `${x(r)},${y(c.pr.precision[j])}`).join(" ")} />
                {c.operating && <circle cx={x(c.operating.recall)} cy={y(c.operating.precision)} r="4.5" fill={CLASS_COLORS[i]} stroke="var(--graphite-900)" strokeWidth="2" />}
              </g>
            ))}
          </g>
          {zoom.drag && <DragBand x1={x(zoom.drag[0])} x2={x(zoom.drag[1])} top={8} bottom={H - P} />}
        </svg>
        </ZoomFrame>
      )}
    </figure>
  )
}

/**
 * Every tag on one axis: each dot is one of its values, placed at the
 * headline metric for frames/boxes with that value. Long spans are the tags
 * that move the model; they sort first.
 */
function Landscape({ ctx, query, threshold, onPick }: { ctx: TaContext; query: string; threshold?: number; onPick: (s: Selector) => void }) {
  const hover = useHover()
  const [open, setOpen] = useState<string | null>(null)
  const [showAll, setShowAll] = useState(false)
  const sc = useQuery({
    queryKey: ["ta-score", query, threshold],
    queryFn: () => taData<Scorecard>(query, { mode: "scorecard", threshold }),
    placeholderData: keepPreviousData,
  })
  // Swing over slices big enough to read (the page's own rule: fewer than 30
  // is an indication, not a measurement); tiny slices still draw, hollow.
  const groups = useMemo(() => (sc.data?.groups ?? []).map((g) => {
    const solid = g.rows.filter((r) => r.headline != null && r.population >= SMALL).map((r) => r.headline!)
    const any = g.rows.some((r) => r.headline != null)
    // Two readable values are needed to say how much a tag moves the score.
    const comparable = solid.length >= 2
    return { ...g, any, comparable, lo: comparable ? Math.min(...solid) : null, hi: comparable ? Math.max(...solid) : null }
  }).filter((g) => g.any).sort((a, b) => (Number(b.comparable) - Number(a.comparable)) || ((b.hi ?? 0) - (b.lo ?? 0)) - ((a.hi ?? 0) - (a.lo ?? 0))), [sc.data])
  const overall = groups[0]?.overall

  return (
    <Section
      title="Where it breaks"
      note="each line is a tag, each dot one of its values, placed at its score; longest lines matter most"
    >
      <div className="rounded-md border border-graphite-800 bg-graphite-900 px-4 py-3" onMouseLeave={hover.hide}>
        {sc.isLoading ? <Skeleton className="h-64" /> : (
          <>
            <div className="num ml-[16rem] mr-[5.5rem] flex justify-between pb-1 text-[10.5px] text-muted-foreground">
              <span>0</span><span>0.25</span><span>0.5</span><span>0.75</span><span>1</span>
            </div>
            <ul className={cn("flex flex-col", sc.isFetching && "opacity-70")}>
              {(showAll ? groups : groups.slice(0, 15)).map((g) => {
                const isOpen = open === g.name
                const scale = (v: number) => `${v * 100}%`
                return (
                  <li key={g.name} className="border-t border-graphite-850 first:border-0">
                    {/* The label and swing toggle the table; each dot opens its own frames. */}
                    <div className="grid w-full grid-cols-[16rem_minmax(0,1fr)_5.5rem] items-center gap-0 py-1.5 hover:bg-graphite-850/60">
                      <button onClick={() => setOpen(isOpen ? null : g.name)} aria-expanded={isOpen}
                        className="truncate pr-3 text-left text-[12.5px]">
                        <Term term={g.label} focusable={false} />
                        <span className="ml-1.5 text-[11px] text-muted-foreground">{g.kind === "box" ? "per box" : g.kind === "person" ? "per person" : "per frame"} · {g.headline_metric.replace("map50_95", "mAP50-95").replace("map50", ctx.report!.ap_label ?? "mAP50")}</span>
                      </button>
                      <span className="relative h-5">
                        {overall != null && g.overall != null && <span aria-hidden className="absolute inset-y-0 w-px bg-tape/60" style={{ left: scale(g.overall) }} />}
                        {g.comparable && <span aria-hidden className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-graphite-600" style={{ left: scale(g.lo!), width: `${(g.hi! - g.lo!) * 100}%` }} />}
                        {g.rows.filter((r) => r.headline != null).map((r) => (
                          <button key={r.value} aria-label={`${g.label} = ${r.value}: ${num(r.headline)}, show its frames`}
                            onClick={() => onPick({ title: `${g.label} = ${r.value}`, params: { clauses: JSON.stringify([[g.name, r.value]]) } })}
                            onMouseMove={(e) => hover.show(e, (
                              <div><div className="font-medium">{g.label}: {r.value}</div>
                                <div className="num mt-0.5">{num(r.headline)} <span className="text-muted-foreground">{r.delta != null && `(${r.delta >= 0 ? "+" : ""}${r.delta.toFixed(3)} vs all)`}</span></div>
                                <div className="num text-muted-foreground">{r.population} {g.population_label}</div>
                                <div className="mt-1 text-fluoro">click for the frames</div></div>
                            ))}
                            className={cn("absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full hover:scale-150 focus-visible:outline-2 focus-visible:outline-fluoro", r.population >= SMALL ? "ring-2 ring-graphite-900" : "border-2 bg-graphite-900")}
                            style={r.population >= SMALL ? { left: scale(r.headline!), background: seq(r.headline!) } : { left: scale(r.headline!), borderColor: seq(r.headline!) }} />
                        ))}
                      </span>
                      <button onClick={() => setOpen(isOpen ? null : g.name)} tabIndex={-1}
                        className="num whitespace-nowrap text-right text-[11.5px] text-muted-foreground" title={g.comparable ? "best minus worst value" : "fewer than two values with 30 or more items"}>{g.comparable ? `swing ${(g.hi! - g.lo!).toFixed(2)}` : "too few"}</button>
                    </div>
                    {isOpen && <TagRows group={g} columns={sc.data!.columns} onPick={(value) => onPick({ title: `${g.label} = ${value}`, params: { clauses: JSON.stringify([[g.name, value]]) } })} />}
                  </li>
                )
              })}
            </ul>
            {groups.length > 15 && (
              <Button variant="outline" size="sm" className="mt-2" onClick={() => setShowAll((x) => !x)}>
                {showAll ? "Show the top 15" : `Show all ${groups.length} tags`}
              </Button>
            )}
            <p className="mt-2 text-[11.5px] text-muted-foreground">The faint tick is the whole-dataset score. Hollow dots are values with fewer than 30 {"items"}: shown, but left out of the swing. Click a dot for that value&apos;s frames; click a tag&apos;s name for its table.</p>
          </>
        )}
      </div>
    </Section>
  )
}

function TagRows({ group, columns, onPick }: { group: Scorecard["groups"][number]; columns: Scorecard["columns"]; onPick: (value: string) => void }) {
  return (
    <ScrollFade className="mb-2 ml-[16rem]">
      <table className="w-full text-[12.5px]">
        <thead><tr className="text-left text-muted-foreground">
          <th className="py-1 pr-3 font-normal">value</th><th className="py-1 pr-3 text-right font-normal">{group.population_label}</th>
          {columns.map((c) => <th key={c.key} className="px-1 py-1 text-center font-normal">{c.label}</th>)}
          <th className="py-1 pl-2 text-right font-normal">vs all</th><th />
        </tr></thead>
        <tbody>
          {group.rows.map((r) => (
            <tr key={r.value} className="border-t border-graphite-850">
              <td className="py-1 pr-3">{r.value}{r.no_ground_truth && <span className="ml-1 text-[11px] text-muted-foreground">no ground truth</span>}</td>
              <td className="num py-1 pr-3 text-right">{r.population}</td>
              {columns.map((c) => {
                const v = r.metrics[c.key]
                return <td key={c.key} className="p-0.5"><span className="num block rounded-[3px] px-1.5 py-1 text-center text-[11.5px]" style={{ background: v == null ? "transparent" : seq(v), color: v == null ? "var(--graphite-600)" : seqInk(v) }}>{v == null ? "—" : v.toFixed(3)}</span></td>
              })}
              <td className={cn("num py-1 pl-2 text-right", (r.delta ?? 0) < 0 ? "text-state-err" : "text-state-ok")}>{r.delta == null ? "—" : `${r.delta >= 0 ? "+" : ""}${r.delta.toFixed(3)}`}</td>
              <td className="py-1 pl-2 text-right"><button onClick={() => onPick(r.value)} className="inline-flex items-center gap-1 text-[12px] text-graphite-200 underline underline-offset-4 hover:text-foreground"><Images className="size-3" />frames</button></td>
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollFade>
  )
}

/** Measured tags as curves along their raw value, loaded when scrolled to. */
function Measured({ ctx, query, threshold, onPick }: { ctx: TaContext; query: string; threshold?: number; onPick: (s: Selector) => void }) {
  const tags = ctx.curve_tags ?? []
  const [all, setAll] = useState(false)
  if (!tags.length) return null
  // The page's own order puts the most informative measures first.
  const shown = all ? tags : tags.slice(0, 6)
  return (
    <Section title="Measured tags" note="the metric along each measured value, with its 95% interval; the strip below is how many fall where">
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2 2xl:grid-cols-3">
        {shown.map((t) => <CurveCard key={t.name} tag={t} query={query} threshold={threshold} onPick={onPick} />)}
      </div>
      {tags.length > 6 && (
        <Button variant="outline" size="sm" className="mt-3" onClick={() => setAll((x) => !x)}>
          {all ? "Show the first 6" : `Show all ${tags.length} measured tags`}
        </Button>
      )}
    </Section>
  )
}

function useVisible<T extends Element>() {
  const ref = useRef<T>(null)
  const [seen, setSeen] = useState(false)
  useEffect(() => {
    if (!ref.current || seen) return
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) setSeen(true) }, { rootMargin: "300px" })
    io.observe(ref.current)
    return () => io.disconnect()
  }, [seen])
  return { ref, seen }
}

function CurveCard({ tag, query, threshold, onPick }: { tag: NonNullable<TaContext["curve_tags"]>[number]; query: string; threshold?: number; onPick: (s: Selector) => void }) {
  const { ref, seen } = useVisible<HTMLElement>()
  const [metric, setMetric] = useState(tag.metrics[0]?.[0] ?? "recall")
  const curve = useQuery({ queryKey: ["ta-curve", query, tag.name, threshold], queryFn: () => taData<Curve>(query, { mode: "curve", tag: tag.name, threshold }), enabled: seen, staleTime: 300_000, placeholderData: keepPreviousData })
  const data = useMemo(() => (curve.data?.points ?? []).map((p, i) => {
    const m = p[metric] as { value: number | null; low: number | null; high: number | null } | undefined
    return { i, x: typeof p.x === "number" ? p.x : i, label: fmtX(p.x as number, tag.x_format), n: p.n, v: m?.value ?? null, band: m && m.low != null && m.high != null ? [m.low, m.high] : null }
  }), [curve.data, metric, tag.x_format])
  const zoom = useRechartsZoom(data, { x: "label", y: ["v", "band"], yBounds: [0, 1] })
  const overall = curve.data?.overall?.[metric]?.value
  const dist = curve.data?.distribution
  const maxCount = Math.max(1, ...(dist?.counts ?? [0]))
  const cfg: ChartConfig = { v: { label: tag.metrics.find((m) => m[0] === metric)?.[1] ?? metric, color: "var(--chart-1)" } }

  return (
    <figure ref={ref} className="flex flex-col rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-3">
      <figcaption className="mb-1 flex items-start gap-2 px-1">
        <span className="min-w-0">
          <span className="label block truncate text-[13px] font-bold uppercase tracking-[0.04em]"><Term term={tag.label} /></span>
          <span className="block truncate text-[11.5px] text-muted-foreground" title={tag.unit}>{tag.kind === "box" ? "per box" : tag.kind === "person" ? "per person" : "per frame"} · {tag.unit}</span>
        </span>
        <select value={metric} onChange={(e) => setMetric(e.target.value)} aria-label={`Metric for ${tag.label}`}
          className="ml-auto h-7 shrink-0 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[11.5px]">
          {tag.metrics.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select>
      </figcaption>
      {!curve.data ? <Skeleton className="h-44" /> : curve.data.mode === "empty" ? (
        <p className="py-8 text-center text-[12.5px] text-muted-foreground">Not measured on these {tag.kind === "box" ? "boxes" : "frames"}.</p>
      ) : (
        <>
          <ZoomFrame zoomed={zoom.zoomed} onReset={zoom.reset}>
          <ChartContainer config={cfg} className="aspect-auto h-40 w-full">
            <ComposedChart data={zoom.view} margin={{ top: 6, right: 6, bottom: 0, left: 0 }} {...zoom.chartProps}
              onClick={(e) => {
                if (zoom.consumeDrag()) return
                const raw = (e as { activeTooltipIndex?: number | string })?.activeTooltipIndex
                const row = raw != null ? zoom.view[Number(raw)] : undefined
                if (row) onPick({ title: `${tag.label}: ${row.label}`, params: { tag: tag.name, point: String(row.i) } })
              }}>
              <CartesianGrid vertical={false} stroke="var(--graphite-800)" />
              <XAxis dataKey="label" tickLine={false} axisLine={false} tick={AX} interval="preserveStartEnd" minTickGap={24} />
              <YAxis domain={zoom.yDomain ?? [0, 1]} tickLine={false} axisLine={false} width={36} allowDataOverflow={zoom.zoomed} tick={AX} tickFormatter={zoom.yDomain ? tickFmt(zoom.yDomain[1] - zoom.yDomain[0], 1) : (v: number) => v.toFixed(1)} />
              <ChartTooltip content={<ChartTooltipContent labelFormatter={(l, p) => `${l} · n=${p?.[0]?.payload?.n ?? ""}`} />} />
              {overall != null && <ReferenceLine y={overall} stroke="var(--tape)" strokeDasharray="3 3" />}
              <Area dataKey="band" stroke="none" fill="var(--chart-1)" fillOpacity={0.12} isAnimationActive={false} connectNulls />
              <Line dataKey="v" type="monotone" stroke="var(--color-v)" strokeWidth={2} dot={{ r: 2.5, fill: "var(--chart-1)", strokeWidth: 0 }} isAnimationActive={false} connectNulls />
              {zoom.area}
            </ComposedChart>
          </ChartContainer>
          </ZoomFrame>
          {dist && dist.counts.length > 0 && !zoom.zoomed && (
            <div aria-hidden className="mx-1 ml-[36px] mt-1 flex h-6 items-end gap-px">
              {dist.counts.map((n, i) => <span key={i} className="flex-1 rounded-t-[1px] bg-graphite-600" style={{ height: `${(n / maxCount) * 100}%` }} />)}
            </div>
          )}
          <p className="mt-1.5 px-1 text-[11.5px] text-muted-foreground">
            measured on <span className="num">{curve.data.measured}</span> of <span className="num">{curve.data.total}</span> · dashed = all · click a point for its {tag.kind === "box" ? "boxes" : "frames"}
          </p>
          {curve.data.caution && <p className="mt-1 px-1 text-[11.5px] text-state-warn">{curve.data.caution}</p>}
        </>
      )}
    </figure>
  )
}

/** Named tags (annotator answers, pose, source) as bars of their headline metric per value. */
function Named({ ctx, onPick }: { ctx: TaContext; onPick: (s: Selector) => void }) {
  const curveNames = new Set((ctx.curve_tags ?? []).map((c) => c.name))
  const bars = (ctx.bars ?? []).filter((b) => !curveNames.has(b.name))
  if (!bars.length) return null
  return (
    <Section title="Named tags" note="the headline metric for each answer; the tick is the whole dataset">
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 2xl:grid-cols-3">
        {bars.map((b) => {
          const overall = b.overall[b.headline]
          const label = b.metrics.find((m) => m[0] === b.headline)?.[1] ?? b.headline
          return (
            <figure key={b.name} className="rounded-md border border-graphite-800 bg-graphite-900 px-3.5 pb-3 pt-3">
              <figcaption className="mb-2 flex items-baseline gap-2">
                <span className="label truncate text-[13px] font-bold uppercase tracking-[0.04em]"><Term term={b.label} /></span>
                <span className="ml-auto shrink-0 text-[11.5px] text-muted-foreground">{label} · per {b.kind === "box" ? "box" : b.kind === "person" ? "person" : "frame"}</span>
              </figcaption>
              <ul className="flex flex-col gap-1">
                {b.rows.map((r) => {
                  const v = r.metrics[b.headline]
                  return (
                    <li key={r.value}>
                      <button onClick={() => onPick({ title: `${b.label} = ${r.value}`, params: { clauses: JSON.stringify([[b.name, r.value]]) } })}
                        className="grid w-full grid-cols-[minmax(0,8rem)_minmax(0,1fr)_3rem] items-center gap-2 rounded-sm px-1 py-0.5 text-left text-[12px] hover:bg-graphite-850">
                        <span className={cn("truncate", r.small && "text-muted-foreground")} title={`${r.value} · ${r.population}`}>{r.value}</span>
                        <span className="relative h-3.5 rounded-[2px] bg-graphite-850">
                          {v != null && <span className="absolute inset-y-0 left-0 rounded-r-[3px]" style={{ width: `${v * 100}%`, background: seq(v) }} />}
                          {overall != null && <span aria-hidden className="absolute -inset-y-0.5 w-0.5 bg-tape" style={{ left: `${overall * 100}%` }} />}
                        </span>
                        <span className="num text-right">{v == null ? "—" : v.toFixed(2)}</span>
                      </button>
                    </li>
                  )
                })}
              </ul>
            </figure>
          )
        })}
      </div>
    </Section>
  )
}

function CrossTab({ ctx, query, threshold, onPick }: { ctx: TaContext; query: string; threshold?: number; onPick: (s: Selector) => void }) {
  const tags = (ctx.report?.tags ?? []).filter((t) => t.usable)
  const [a, setA] = useState(tags[0]?.name ?? "")
  const [b, setB] = useState(tags[1]?.name ?? "")
  const [metric, setMetric] = useState("")
  const [go, setGo] = useState<{ a: string; b: string; metric: string } | null>(null)
  const cross = useQuery({ queryKey: ["ta-cross", query, go, threshold], queryFn: () => taData<Cross>(query, { mode: "cross", tag_a: go!.a, tag_b: go!.b, metric: go!.metric, threshold }), enabled: !!go, placeholderData: keepPreviousData })
  if (tags.length < 2) return null
  const sel = "h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-2 text-[12.5px]"
  return (
    <Section title="Cross-tab" note="two tags against each other; shade = the metric in that cell">
      <div className="rounded-md border border-graphite-800 bg-graphite-900 p-3">
        <div className="mb-3 flex flex-wrap items-center gap-2 text-[12.5px]">
          <span className="text-muted-foreground">Rows</span>
          <select className={sel} value={a} onChange={(e) => setA(e.target.value)}>{tags.map((t) => <option key={t.name} value={t.name}>{t.label}</option>)}</select>
          <span className="text-muted-foreground">columns</span>
          <select className={sel} value={b} onChange={(e) => setB(e.target.value)}>{tags.map((t) => <option key={t.name} value={t.name}>{t.label}</option>)}</select>
          <span className="text-muted-foreground">metric</span>
          <select className={sel} value={metric} onChange={(e) => setMetric(e.target.value)}>
            <option value="">headline</option>
            {(cross.data?.metrics ?? ctx.report!.frame_metrics).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
          <Button size="sm" disabled={!a || !b || a === b} onClick={() => setGo({ a, b, metric })}>Build grid</Button>
        </div>
        {cross.isFetching && !cross.data && <Skeleton className="h-40" />}
        {cross.error && <p className="text-[12.5px] text-state-err">{(cross.error as Error).message}</p>}
        {cross.data && (
          <ScrollFade className={cn(cross.isFetching && "opacity-70")}>
            <table className="border-separate border-spacing-[2px] text-[12px]">
              <thead><tr>
                <th className="pr-3 text-right text-[11px] font-normal text-muted-foreground">{cross.data.metric_label}</th>
                {cross.data.columns.map((col) => <th key={col} className="min-w-20 px-1 pb-1 text-center font-normal text-graphite-200">{col}</th>)}
              </tr></thead>
              <tbody>
                {cross.data.rows.map((r) => (
                  <tr key={r.label}>
                    <th scope="row" className="pr-3 text-right font-normal text-graphite-200">{r.label}</th>
                    {r.cells.map((cell) => (
                      <td key={cell.column} className="p-0">
                        <button disabled={!cell.population}
                          onClick={() => onPick({ title: `${r.label} × ${cell.column}`, params: { clauses: JSON.stringify([[cross.data!.tag_a, cell.row], [cross.data!.tag_b, cell.column]]) } })}
                          className="num flex h-12 w-full min-w-20 flex-col items-center justify-center rounded-[3px] disabled:cursor-default"
                          style={{ background: cell.value == null ? "var(--graphite-850)" : seq(cell.value), color: cell.value == null ? "var(--graphite-600)" : seqInk(cell.value) }}>
                          <span className="text-[12.5px]">{cell.value == null ? "—" : cell.value.toFixed(3)}</span>
                          <span className="text-[10px] opacity-75">{cell.population} {cross.data!.population_label}</span>
                        </button>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollFade>
        )}
      </div>
    </Section>
  )
}
