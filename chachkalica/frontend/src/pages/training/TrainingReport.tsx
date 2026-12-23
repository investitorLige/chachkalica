import { useEffect, useState } from "react"
import { Link, useParams } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { CartesianGrid, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts"
import { ArrowUpRight, ChevronLeft, ChevronRight, Star, Triangle } from "lucide-react"
import { api, classicUrl } from "@/lib/api"
import type { Epoch } from "@/lib/types"
import { duration, stamp } from "@/lib/format"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { StatusBadge, toneOf } from "@/components/StatusBadge"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Input } from "@/components/ui/input"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { tickFmt, ZoomFrame } from "@/components/visual/zoom"
import { useRechartsZoom } from "@/components/visual/zoomRecharts"
import { classicGet, PANEL, type HardImage, type ReportData, type TrainingReportCtx } from "./trApi"
import { BoxOverlay, Note, SectionTitle } from "./shared"

const TERMINAL = new Set(["ok", "error"])
const PRED = "var(--chart-2)"
const GT = "var(--chart-3)"

const LOSS: ChartConfig = { train_loss: { label: "Train", color: "var(--chart-2)" }, val_loss: { label: "Val", color: "var(--chart-3)" } }
const MAP: ChartConfig = { map50: { label: "mAP50", color: "var(--chart-1)" }, map50_95: { label: "mAP50–95", color: "var(--chart-4)" } }
const PR: ChartConfig = {
  precision: { label: "Precision", color: "var(--chart-2)" },
  recall: { label: "Recall", color: "var(--chart-3)" },
  f1: { label: "F1", color: "var(--chart-1)" },
}
const LR: ChartConfig = { lr: { label: "Learning rate", color: "var(--chart-1)" } }

type Row = { key: string; label: string; exp?: boolean; better?: "up" | "down" }
const ROWS: Row[] = [
  { key: "train_loss", label: "Train loss", better: "down" },
  { key: "val_loss", label: "Val loss", better: "down" },
  { key: "map50", label: "mAP50", better: "up" },
  { key: "map50_95", label: "mAP50–95", better: "up" },
  { key: "precision", label: "Precision", better: "up" },
  { key: "recall", label: "Recall", better: "up" },
  { key: "f1", label: "F1", better: "up" },
  { key: "lr", label: "Learning rate", exp: true },
]

function fmt(v: unknown, exp?: boolean): string | null {
  if (v === null || v === undefined || (typeof v === "number" && Number.isNaN(v))) return null
  if (typeof v !== "number") return String(v)
  return exp ? v.toExponential(2) : v.toFixed(4)
}

/**
 * The live training report, native: epoch status, the latest epoch's metrics,
 * curves over epochs (learning rate included) and the hardest validation
 * images with their boxes. Polls the classic `report/metrics/` endpoint while
 * the run is live, exactly like the classic page.
 */
export function TrainingReport() {
  const { pk = "" } = useParams()
  const shell = useQuery({
    queryKey: ["training-report", pk],
    queryFn: () => api.get<TrainingReportCtx>(`/api/training/runs/${pk}/report`),
  })
  if (shell.error) return <ErrorPanel message={(shell.error as Error).message} />
  if (!shell.data) return <TableSkeleton />
  return <Report ctx={shell.data} />
}

function Report({ ctx }: { ctx: TrainingReportCtx }) {
  const live = useQuery({
    queryKey: ["training-report-metrics", ctx.pk],
    queryFn: () => classicGet<ReportData>(ctx.urls.metrics, { run: ctx.pk }),
    initialData: ctx.report,
    refetchInterval: (q) => (TERMINAL.has(q.state.data?.status ?? "") ? false : 5_000),
  })
  const data = live.data
  const [picked, setPicked] = useState<string | null>(null)
  const run = data.runs.find((r) => r.run_name === picked) ?? data.runs[0] ?? null
  const epochs = run?.epochs ?? []
  const last = epochs[epochs.length - 1] ?? null
  const prev = epochs[epochs.length - 2] ?? null
  const best = [...epochs].reverse().find((e) => e.is_best) ?? null
  const terminal = TERMINAL.has(data.status)
  const total = data.total_epochs
  const done = last ? (last.epoch ?? epochs.length) : null
  const tone = toneOf(data.status)
  const rows = [...ROWS]
  if (last?.best_metric && last.best_metric !== "val_map50") rows.push({ key: "best_metric_score", label: String(last.best_metric) })
  const area = "training"
  const detail = `/${area}/${ctx.resource}/${ctx.pk}`

  return (
    <>
      <PageHeader
        title={<>Live report <span className="text-graphite-400">·</span> run #{ctx.pk}</>}
        crumbs={[
          { label: "Training", to: "/training" },
          { label: ctx.resource === "training.finetuningrun" ? "Fine-tuning runs" : "Runs", to: `/${area}/${ctx.resource}` },
          { label: ctx.label, to: detail },
          { label: "Live report" },
        ]}
        meta={
          <>
            <StatusBadge status={data.status} detail={ctx.status_display} />
            {ctx.experiment && <span>experiment <span className="text-graphite-200">{ctx.experiment}</span></span>}
            <span>{terminal ? `run finished (${data.status}); live updates stopped` : "updating live every 5 s"}</span>
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild>
              <a href={classicUrl(ctx.urls.classic)}>Classic page <ArrowUpRight className="size-3.5" /></a>
            </Button>
            <Button variant="outline" size="sm" asChild><Link to={detail}>Run details</Link></Button>
          </>
        }
      />

      <div className={cn("relative mb-6 flex flex-wrap items-center gap-x-8 gap-y-2 overflow-hidden rounded-md px-4 py-3", tone === "run" ? "band" : "bg-graphite-900")}>
        <Stat dark={tone === "run"} label="Epoch" value={<>{done ?? "—"}<span className={tone === "run" ? "text-graphite-700" : "text-muted-foreground"}>/{total ?? "?"}</span></>} />
        <Stat dark={tone === "run"} label="Elapsed" value={duration(ctx.started_at, terminal ? ctx.finished_at : null)} />
        <Stat dark={tone === "run"} label="Started" value={stamp(ctx.started_at)} />
        {best && (
          <Stat
            dark={tone === "run"}
            label="Best epoch"
            value={
              <span className="inline-flex items-center gap-1.5">
                <Star className="size-3.5 fill-current" aria-hidden />{best.epoch}
                {fmt(best.best_metric_score) && (
                  <span className={cn("text-[13px]", tone === "run" ? "text-graphite-800" : "text-muted-foreground")}>
                    {String(best.best_metric || "score")} {fmt(best.best_metric_score)}
                  </span>
                )}
              </span>
            }
          />
        )}
        {total != null && done != null && (
          <div aria-hidden className={cn("absolute inset-x-0 bottom-0 h-[3px]", tone === "run" ? "bg-graphite-950/20" : "bg-graphite-800")}>
            <div className={cn("h-full", tone === "run" ? "bg-graphite-950" : tone === "err" ? "bg-state-err" : "bg-state-ok")} style={{ width: `${Math.min(1, Number(done) / total) * 100}%` }} />
          </div>
        )}
      </div>

      {ctx.last_error && (
        <div role="alert" className="mb-6 rounded-md border border-state-err/40 bg-state-err/5 px-4 py-2.5 text-[13px]">
          <span className="font-medium text-state-err">Last error: </span>
          <span className="num text-[12.5px] text-graphite-200">{ctx.last_error}</span>
        </div>
      )}

      {data.runs.length > 0 && (
        <div role="tablist" aria-label="Internal run" className="mb-6 flex flex-wrap items-center gap-1">
          <span className="label mr-2 text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">Internal run</span>
          {data.runs.map((r) => (
            <button
              key={r.run_name}
              role="tab"
              aria-selected={r.run_name === run?.run_name}
              onClick={() => setPicked(r.run_name)}
              className={cn("rounded-[3px] px-2.5 py-1 text-[12.5px]", r.run_name === run?.run_name ? "bg-graphite-800 text-foreground" : "text-muted-foreground hover:bg-graphite-900")}
            >
              <span className="num">{r.run_name}</span>
              <span className="ml-1.5 text-[11.5px] text-muted-foreground">
                {r.epochs.length} epochs{r.has_hard_images ? ` · ${r.hard_image_count} hard` : ""}
              </span>
            </button>
          ))}
        </div>
      )}

      <section aria-label="Latest epoch metrics" className="mb-8">
        <SectionTitle sub={last ? `epoch ${last.epoch}, change since the previous epoch` : undefined}>Latest epoch</SectionTitle>
        <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-3 lg:grid-cols-4 2xl:grid-cols-8">
          {rows.map((r) => {
            const v = last?.[r.key]
            const p = prev?.[r.key]
            const d = !r.exp && typeof v === "number" && typeof p === "number" ? v - p : null
            const good = d === null || !r.better ? null : r.better === "up" ? d >= 0 : d <= 0
            const shown = fmt(v, r.exp)
            return (
              <div key={r.key} className="bg-graphite-900 px-4 py-3">
                <dt className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{r.label}</dt>
                <dd className="mt-0.5 flex flex-wrap items-baseline gap-x-2">
                  <span className={cn("num text-[18px]", shown === null && "text-graphite-600")}>{shown ?? "—"}</span>
                  {d !== null && Math.abs(d) > 1e-6 && (
                    <span className={cn("num inline-flex items-center gap-0.5 text-[12px]", good === null ? "text-muted-foreground" : good ? "text-state-ok" : "text-state-err")}>
                      <Triangle className={cn("size-2.5 fill-current", d < 0 && "rotate-180")} aria-hidden />
                      {Math.abs(d).toFixed(4)}
                    </span>
                  )}
                </dd>
              </div>
            )
          })}
        </dl>
      </section>

      <section aria-label="Metrics over epochs" className="mb-10">
        <SectionTitle>Metrics over epochs</SectionTitle>
        {epochs.length === 0 ? (
          <p className="rounded-md border border-dashed border-graphite-700 px-4 py-6 text-[13.5px] text-muted-foreground">
            No epochs recorded yet. Curves appear after the trainer writes its first epoch to <span className="num">history.yaml</span>.
          </p>
        ) : (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Curve title="Loss" config={LOSS} data={epochs} total={total} best={best?.epoch} />
            <Curve title="mAP" config={MAP} data={epochs} total={total} best={best?.epoch} />
            <Curve title="Precision · recall · F1" config={PR} data={epochs} total={total} best={best?.epoch} />
            <Curve title="Learning rate" config={LR} data={epochs} total={total} best={best?.epoch} log />
          </div>
        )}
      </section>

      <HardImages ctx={ctx} run={run} />
    </>
  )
}

function Stat({ label, value, dark }: { label: string; value: React.ReactNode; dark?: boolean }) {
  return (
    <div className="min-w-0">
      <div className={cn("label text-[12px] font-bold uppercase tracking-[0.06em]", dark ? "text-graphite-800" : "text-muted-foreground")}>{label}</div>
      <div className="num truncate text-[17px] leading-tight">{value}</div>
    </div>
  )
}

function Curve({ title, config, data, total, best, log }: {
  title: string; config: ChartConfig; data: Epoch[]; total: number | null; best?: number; log?: boolean
}) {
  const keys = Object.keys(config).filter((k) => data.some((e) => typeof e[k] === "number" && (!log || (e[k] as number) > 0)))
  const zoom = useRechartsZoom(data, { x: "epoch", y: keys })
  // A log axis takes its own range; only the epoch window zooms there.
  const yd = log ? undefined : zoom.yDomain
  const tick = { fill: "var(--graphite-400)", fontSize: 11, fontFamily: "JetBrains Mono" }
  return (
    <figure className={cn(PANEL, "px-3 pb-2 pt-3")}>
      <figcaption className="mb-1 flex items-center gap-3 px-1">
        <span className="label text-[13px] font-bold uppercase tracking-[0.05em]">{title}</span>
        {log && <span className="text-[11.5px] text-muted-foreground">log scale</span>}
        {keys.length > 1 && (
          <span className="ml-auto flex gap-3">
            {keys.map((k) => (
              <span key={k} className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
                <span aria-hidden className="h-0.5 w-3 rounded-full" style={{ background: config[k].color }} />
                {config[k].label}
              </span>
            ))}
          </span>
        )}
      </figcaption>
      {keys.length === 0 ? (
        <p className="flex h-56 items-center justify-center text-[12.5px] text-muted-foreground">Not recorded for this run.</p>
      ) : (
        <ZoomFrame zoomed={zoom.zoomed} onReset={zoom.reset}>
          <ChartContainer config={config} className="aspect-auto h-56 w-full">
            <LineChart data={zoom.view} margin={{ top: 6, right: 8, bottom: 0, left: log ? 4 : -8 }} {...zoom.chartProps}>
              <CartesianGrid vertical={false} stroke="var(--graphite-800)" />
              <XAxis dataKey="epoch" type="number" domain={zoom.xDomain ?? [1, total ?? "dataMax"]} tickLine={false} axisLine={false} tick={tick} allowDecimals={false} />
              {log ? (
                <YAxis scale="log" domain={["auto", "auto"]} tickLine={false} axisLine={false} width={56} tick={tick}
                  tickFormatter={(v: number) => v.toExponential(0)} allowDataOverflow />
              ) : (
                <YAxis domain={yd ?? ["auto", "auto"]} tickLine={false} axisLine={false} width={44} allowDataOverflow={zoom.zoomed} tick={tick}
                  tickFormatter={yd ? tickFmt(yd[1] - yd[0], 2) : (v: number) => (Math.abs(v) < 10 ? v.toFixed(2) : v.toFixed(0))} />
              )}
              {best && <ReferenceLine x={best} stroke="var(--tape)" strokeDasharray="3 3" label={{ value: "best", position: "insideTopRight", fill: "var(--tape)", fontSize: 11 }} />}
              <ChartTooltip content={<ChartTooltipContent labelFormatter={(_, p) => `Epoch ${p?.[0]?.payload?.epoch ?? ""}`}
                formatter={log ? (v, name) => <span className="flex w-full justify-between gap-3"><span className="text-muted-foreground">{config[String(name)]?.label}</span><span className="num">{Number(v).toExponential(2)}</span></span> : undefined} />} />
              {keys.map((k) => (
                <Line key={k} dataKey={k} type="monotone" stroke={`var(--color-${k})`} strokeWidth={2} dot={false} connectNulls isAnimationActive={false} />
              ))}
              {zoom.area}
            </LineChart>
          </ChartContainer>
        </ZoomFrame>
      )}
    </figure>
  )
}

// ── hardest validation images ───────────────────────────────────────────────

function HardImages({ ctx, run }: { ctx: TrainingReportCtx; run: ReportData["runs"][number] | null }) {
  const h = ctx.hard_images
  const count = run?.has_hard_images ? run.hard_image_count : 0
  const [index, setIndex] = useState(0)
  const [conf, setConf] = useState(h.score_threshold ?? 0.25)
  const [showGt, setShowGt] = useState(true)
  const [loadedSrc, setLoadedSrc] = useState<string | null>(null)
  const runName = run?.run_name ?? ""

  // A different internal run starts at its first image.
  useEffect(() => setIndex(0), [runName])
  const i = Math.min(index, Math.max(0, count - 1))

  const img = useQuery({
    queryKey: ["hard-image", ctx.pk, runName, i],
    queryFn: () => classicGet<HardImage>(ctx.urls.hard_data, { run: ctx.pk, run_name: runName, index: i }),
    enabled: count > 0,
    staleTime: Infinity,
  })
  const cur = img.data
  const src = cur ? `${classicUrl(ctx.urls.hard_image)}?${run?.query}&image_token=${encodeURIComponent(cur.image_token)}` : null

  useEffect(() => {
    if (count === 0) return
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return
      if (e.key === "ArrowLeft") setIndex((x) => Math.max(0, x - 1))
      else if (e.key === "ArrowRight") setIndex((x) => Math.min(count - 1, x + 1))
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [count])

  const saved = cur?.predictions.length ?? 0
  const np = cur?.num_predictions ?? saved
  const preds = (cur?.predictions ?? []).filter((b) => (b.confidence ?? 0) >= conf)

  return (
    <section aria-label="Hardest validation images">
      <SectionTitle sub={count ? `${count} in ${runName}` : undefined}>Hardest validation images</SectionTitle>
      <p className="max-w-[900px] text-[13px] text-graphite-200">
        Ranked by <span className="num text-foreground">{h.metric || "—"}</span>
        {h.metric_description && <> ({h.metric_description})</>}, at IoU ≥ <span className="num">{h.iou_threshold ?? "—"}</span>,
        score ≥ <span className="num">{h.score_threshold ?? "—"}</span>
        {h.operating_nms_threshold != null && <>, class-aware NMS <span className="num">{h.operating_nms_threshold}</span></>}.
        Up to <span className="num">{h.max_display_predictions ?? 20}</span> highest-confidence predictions are saved per image; the
        confidence slider filters which are drawn.
      </p>

      {count === 0 ? (
        <p className="mt-4 rounded-md border border-dashed border-graphite-700 px-4 py-6 text-[13.5px] text-muted-foreground">
          No hardest-val-images artifact for this internal run yet. It appears after its first validation mAP pass has completed.
        </p>
      ) : (
        <>
          <div className="mt-4 flex flex-wrap items-center gap-x-6 gap-y-3">
            <div className="flex items-center gap-1.5">
              <Button variant="outline" size="icon-sm" aria-label="Previous image" disabled={i <= 0} onClick={() => setIndex(i - 1)}><ChevronLeft /></Button>
              <Input
                key={i}
                type="number"
                min={1}
                max={count}
                defaultValue={i + 1}
                aria-label="Image number"
                className="num h-8 w-20"
                onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur() }}
                onBlur={(e) => { const v = parseInt(e.target.value, 10); if (!Number.isNaN(v)) setIndex(Math.min(Math.max(v - 1, 0), count - 1)) }}
              />
              <span className="num text-[13px] text-muted-foreground">/ {count}</span>
              <Button variant="outline" size="icon-sm" aria-label="Next image" disabled={i >= count - 1} onClick={() => setIndex(i + 1)}><ChevronRight /></Button>
            </div>
            <label className="flex items-center gap-2 text-[13px]">
              <span className="text-muted-foreground">Confidence ≥</span>
              <span className="num w-12">{conf.toFixed(3)}</span>
              <input type="range" min={0} max={1} step={0.001} value={conf} onChange={(e) => setConf(parseFloat(e.target.value))} className="w-44 accent-[var(--fluoro)]" />
            </label>
            <label className="flex items-center gap-2 text-[13px]">
              <Checkbox checked={showGt} onCheckedChange={(v) => setShowGt(v === true)} /> Show ground truth
            </label>
            <span className="flex items-center gap-4 text-[12px] text-muted-foreground">
              <span className="flex items-center gap-1.5"><span aria-hidden className="size-3 border-2" style={{ borderColor: PRED }} />prediction</span>
              <span className="flex items-center gap-1.5"><span aria-hidden className="size-3 border-2 border-dashed" style={{ borderColor: GT }} />ground truth</span>
            </span>
          </div>

          <div className="mt-3 min-h-[20px] text-[13px]">
            {img.error ? (
              <span className="text-state-err">{(img.error as Error).message}</span>
            ) : !cur ? (
              <span className="text-muted-foreground">Loading image {i + 1} / {count}…</span>
            ) : (
              <span>
                <span className="num text-foreground">{cur.image}</span>
                <span className="text-muted-foreground"> · {np} prediction(s){saved < np ? ` (${saved} highest-confidence saved)` : ""}, {cur.ground_truth.length} ground-truth box(es)</span>
              </span>
            )}
          </div>
          {cur && cur.difficulty != null && (
            <p className="mt-1 text-[12.5px] text-graphite-200">
              This image · difficulty <span className="num">{cur.difficulty}</span>
              {cur.f1 != null ? (
                <> = 1 − F1 <span className="num">{cur.f1}</span> + 0.25 × localization penalty <span className="num">{cur.localization_penalty}</span> ·{" "}
                  <span className="num">{cur.missed}</span> missed, <span className="num">{cur.false_positives}</span> false positive(s), <span className="num">{cur.wrong_class}</span> wrong class</>
              ) : (
                <> = <span className="num">{cur.missed}</span> missed + <span className="num">{cur.false_positives}</span> false positive(s) +{" "}
                  <span className="num">{cur.wrong_class}</span> wrong class + <span className="num">{cur.loc_error}</span> localization slack</>
              )}
            </p>
          )}

          {src && (
            <div className="relative mt-3 inline-block max-w-full overflow-visible rounded-[3px] bg-graphite-900">
              <img src={src} alt={cur?.image ?? ""} className="block h-auto max-h-[78vh] max-w-full" onLoad={() => setLoadedSrc(src)} />
              {loadedSrc === src && cur && (
                <>
                  {showGt && <BoxOverlay boxes={cur.ground_truth.map((b) => ({ ...b, label: b.class_name }))} color={GT} dashed />}
                  <BoxOverlay boxes={preds.map((b) => ({ ...b, label: `${b.class_name} ${Math.round((b.confidence ?? 0) * 100)}%` }))} color={PRED} />
                </>
              )}
            </div>
          )}
          <Note>← → step through the images.</Note>
        </>
      )}
    </section>
  )
}
