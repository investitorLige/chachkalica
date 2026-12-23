import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { Link } from "react-router"
import { CartesianGrid, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts"
import { tickFmt, ZoomFrame } from "@/components/visual/zoom"
import { useRechartsZoom } from "@/components/visual/zoomRecharts"
import { ArrowUpRight, Triangle } from "lucide-react"
import { api } from "@/lib/api"
import type { Epoch, TrainingLive } from "@/lib/types"
import { duration, num, stamp } from "@/lib/format"
import { toneOf } from "@/components/StatusBadge"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Skeleton } from "@/components/ui/skeleton"
import { cn } from "@/lib/utils"
import { ScrollFade } from "@/components/data/ScrollFade"

const LOSS: ChartConfig = {
  train_loss: { label: "Train loss", color: "var(--chart-2)" },
  val_loss: { label: "Val loss", color: "var(--chart-3)" },
}
const MAP: ChartConfig = {
  map50: { label: "mAP50", color: "var(--chart-1)" },
  map50_95: { label: "mAP50–95", color: "var(--chart-5)" },
}
const PR: ChartConfig = {
  precision: { label: "Precision", color: "var(--chart-2)" },
  recall: { label: "Recall", color: "var(--chart-4)" },
  f1: { label: "F1", color: "var(--chart-1)" },
}

const HEADLINE: { key: string; label: string; better: "up" | "down" }[] = [
  { key: "map50", label: "mAP50", better: "up" },
  { key: "map50_95", label: "mAP50–95", better: "up" },
  { key: "precision", label: "Precision", better: "up" },
  { key: "recall", label: "Recall", better: "up" },
  { key: "val_loss", label: "Val loss", better: "down" },
]

export function TrainingLivePanel({ pk }: { pk: string }) {
  const { data, isLoading } = useQuery({
    queryKey: ["training-live", pk],
    queryFn: () => api.get<TrainingLive>(`/api/training/runs/${pk}/live`),
    refetchInterval: (q) => (["run", "wait", "warn"].includes(toneOf(q.state.data?.status)) ? 5_000 : false),
  })
  const [runName, setRunName] = useState<string | null>(null)

  if (isLoading || !data) return <Skeleton className="mb-8 h-[420px] w-full" />

  const run = data.runs.find((r) => r.run_name === runName) ?? data.runs[0]
  const epochs = run?.epochs ?? []
  const last = epochs[epochs.length - 1]
  const prev = epochs[epochs.length - 2]
  const best = epochs.reduce<Epoch | null>((b, e) => (e.is_best ? e : b), null)
    ?? epochs.reduce<Epoch | null>((b, e) => (b === null || Number(e.map50 ?? 0) > Number(b.map50 ?? 0) ? e : b), null)
  const total = data.total_epochs ?? null
  const done = last?.epoch ?? 0
  const progress = total ? Math.min(1, done / total) : null
  const tone = toneOf(data.status)
  const result = data.results.find((r) => r.run_name === run?.run_name)

  return (
    <section aria-label="Live training" className="mb-8 flex flex-col gap-4">
      <div className={cn("relative flex flex-wrap items-center gap-x-8 gap-y-2 overflow-hidden rounded-md px-4 py-3", tone === "run" ? "band" : "bg-graphite-900")}>
        <div>
          <div className={cn("label text-[12px] font-bold uppercase tracking-[0.06em]", tone === "run" ? "text-graphite-800" : "text-muted-foreground")}>Epoch</div>
          <div className="num text-[22px] font-medium leading-tight">
            {done || "—"}<span className={tone === "run" ? "text-graphite-700" : "text-muted-foreground"}>/{total ?? "?"}</span>
          </div>
        </div>
        <Stat label="Elapsed" value={duration(data.started_at, tone === "run" ? null : data.finished_at)} dark={tone === "run"} />
        <Stat label="Started" value={stamp(data.started_at)} dark={tone === "run"} />
        {data.experiment && <Stat label="Experiment" value={data.experiment} dark={tone === "run"} plain />}
        <Link
          to={`/training/report/${data.pk}`}
          className={cn("ml-auto inline-flex items-center gap-1 text-[13px] underline underline-offset-4", tone === "run" ? "text-graphite-900" : "text-graphite-200")}
        >
          Full report{run?.has_hard_images ? ` · ${run.hard_image_count} hard images` : ""} <ArrowUpRight className="size-3.5" />
        </Link>
        {progress !== null && (
          <div aria-hidden className={cn("absolute inset-x-0 bottom-0 h-[3px]", tone === "run" ? "bg-graphite-950/20" : "bg-graphite-800")}>
            <div className={cn("h-full", tone === "run" ? "bg-graphite-950" : tone === "err" ? "bg-state-err" : "bg-state-ok")} style={{ width: `${progress * 100}%` }} />
          </div>
        )}
      </div>

      {data.last_error && (
        <div role="alert" className="rounded-md border border-state-err/40 bg-state-err/5 px-4 py-2.5 text-[13px]">
          <span className="font-medium text-state-err">Last error: </span>
          <span className="num text-[12.5px] text-graphite-200">{data.last_error}</span>
        </div>
      )}

      {data.runs.length > 1 && (
        <div role="tablist" aria-label="Internal runs" className="flex flex-wrap gap-1">
          {data.runs.map((r) => (
            <button
              key={r.run_name}
              role="tab"
              aria-selected={r.run_name === run?.run_name}
              onClick={() => setRunName(r.run_name)}
              className={cn(
                "num rounded-[3px] px-2.5 py-1 text-[12px]",
                r.run_name === run?.run_name ? "bg-graphite-800 text-foreground" : "text-muted-foreground hover:bg-graphite-900",
              )}
            >
              {r.run_name}
            </button>
          ))}
        </div>
      )}

      {epochs.length === 0 ? (
        <p className="rounded-md border border-dashed border-graphite-700 px-4 py-6 text-[13.5px] text-muted-foreground">
          No epochs recorded yet. Curves appear after the trainer writes its first epoch to <span className="num">history.yaml</span>.
        </p>
      ) : (
        <>
          <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-3 xl:grid-cols-5">
            {HEADLINE.map((h) => {
              const v = last?.[h.key]
              const p = prev?.[h.key]
              const d = typeof v === "number" && typeof p === "number" ? v - p : null
              const good = d === null ? null : h.better === "up" ? d >= 0 : d <= 0
              return (
                <div key={h.key} className="bg-graphite-900 px-4 py-3">
                  <dt className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{h.label}</dt>
                  <dd className="mt-0.5 flex items-baseline gap-2">
                    <span className="num text-[20px]">{num(v)}</span>
                    {d !== null && Math.abs(d) > 1e-6 && (
                      <span className={cn("num inline-flex items-center gap-0.5 text-[12px]", good ? "text-state-ok" : "text-state-err")}>
                        <Triangle className={cn("size-2.5 fill-current", d < 0 && "rotate-180")} aria-hidden />
                        {Math.abs(d).toFixed(3)}
                      </span>
                    )}
                  </dd>
                  {best && h.key === "map50" && (
                    <p className="mt-0.5 text-[12px] text-muted-foreground">
                      best <span className="num text-graphite-200">{num(best.map50)}</span> at epoch <span className="num">{best.epoch}</span>
                    </p>
                  )}
                </div>
              )
            })}
          </dl>
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
            <Curve title="Loss" config={LOSS} data={epochs} total={total} best={best?.epoch} />
            <Curve title="mAP" config={MAP} data={epochs} total={total} best={best?.epoch} domain={[0, 1]} />
            <Curve title="Precision · recall · F1" config={PR} data={epochs} total={total} best={best?.epoch} domain={[0, 1]} />
          </div>
        </>
      )}

      {result && <PerClass result={result} />}
    </section>
  )
}

function Stat({ label, value, dark, plain }: { label: string; value: string; dark?: boolean; plain?: boolean }) {
  return (
    <div className="min-w-0">
      <div className={cn("label text-[12px] font-bold uppercase tracking-[0.06em]", dark ? "text-graphite-800" : "text-muted-foreground")}>{label}</div>
      <div className={cn("truncate text-[15px] leading-tight", !plain && "num")}>{value}</div>
    </div>
  )
}

function Curve({ title, config, data, total, best, domain }: {
  title: string; config: ChartConfig; data: Epoch[]; total: number | null; best?: number; domain?: [number, number]
}) {
  const keys = Object.keys(config).filter((k) => data.some((e) => typeof e[k] === "number"))
  const zoom = useRechartsZoom(data, { x: "epoch", y: keys, yBounds: domain })
  const yd = zoom.yDomain ?? domain
  return (
    <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-3">
      <figcaption className="mb-1 flex items-center gap-3 px-1">
        <span className="label text-[13px] font-bold uppercase tracking-[0.05em]">{title}</span>
        <span className="ml-auto flex gap-3">
          {keys.map((k) => (
            <span key={k} className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
              <span aria-hidden className="h-0.5 w-3 rounded-full" style={{ background: config[k].color }} />
              {config[k].label}
            </span>
          ))}
        </span>
      </figcaption>
      <ZoomFrame zoomed={zoom.zoomed} onReset={zoom.reset}>
      <ChartContainer config={config} className="aspect-auto h-52 w-full">
        <LineChart data={zoom.view} margin={{ top: 6, right: 8, bottom: 0, left: -8 }} {...zoom.chartProps}>
          <CartesianGrid vertical={false} stroke="var(--graphite-800)" />
          <XAxis dataKey="epoch" type="number" domain={zoom.xDomain ?? [1, total ?? "dataMax"]} tickLine={false} axisLine={false}
            tick={{ fill: "var(--graphite-400)", fontSize: 11, fontFamily: "JetBrains Mono" }} allowDecimals={false} />
          <YAxis domain={yd ?? ["auto", "auto"]} tickLine={false} axisLine={false} width={44} allowDataOverflow={zoom.zoomed}
            tick={{ fill: "var(--graphite-400)", fontSize: 11, fontFamily: "JetBrains Mono" }}
            tickFormatter={yd ? tickFmt(yd[1] - yd[0], domain ? 2 : 1) : (v: number) => v.toFixed(1)} />
          {best && <ReferenceLine x={best} stroke="var(--tape)" strokeDasharray="3 3" label={{ value: "best", position: "insideTopRight", fill: "var(--tape)", fontSize: 11 }} />}
          <ChartTooltip content={<ChartTooltipContent labelFormatter={(_, p) => `Epoch ${p?.[0]?.payload?.epoch ?? ""}`} />} />
          {keys.map((k) => (
            <Line key={k} dataKey={k} type="monotone" stroke={`var(--color-${k})`} strokeWidth={1.75} dot={false} isAnimationActive={false} />
          ))}
          {zoom.area}
        </LineChart>
      </ChartContainer>
      </ZoomFrame>
    </figure>
  )
}

type PerClassRow = { class_name?: string; ap50?: number; ap50_95?: number; precision?: number; recall?: number; f1?: number; prediction_count?: number; ground_truth_count?: number }

function PerClass({ result }: { result: TrainingLive["results"][number] }) {
  const split = (result.test && Object.keys(result.test).length ? result.test : result.val) as { per_class?: Record<string, PerClassRow> }
  const which = result.test && Object.keys(result.test).length ? "Test" : "Validation"
  const rows = Object.values(split?.per_class ?? {})
  if (!rows.length) return null
  return (
    <section aria-label="Per-class results">
      <h2 className="label mb-2 text-[15px] font-bold uppercase tracking-[0.04em] text-graphite-200">
        {which} by class <span className="font-normal normal-case tracking-normal text-muted-foreground">· best epoch {result.best_epoch ?? "—"}</span>
      </h2>
      <ScrollFade className="rounded-md border border-graphite-800">
        <table className="w-full text-[13px]">
          <thead className="bg-graphite-900 text-left">
            <tr>
              {["Class", "AP50", "AP50–95", "Precision", "Recall", "F1", "Predictions", "Ground truth"].map((h, i) => (
                <th key={h} className={cn("label px-3 py-2 text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400", i > 0 && "text-right")}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.class_name} className="border-t border-graphite-850">
                <td className="px-3 py-2 font-medium">{r.class_name}</td>
                <td className="px-3 py-2 text-right">
                  <span className="relative inline-flex items-center gap-2">
                    <span aria-hidden className="h-1.5 w-16 rounded-full bg-graphite-800">
                      <span className="block h-full rounded-full bg-fluoro" style={{ width: `${(r.ap50 ?? 0) * 100}%` }} />
                    </span>
                    <span className="num">{num(r.ap50)}</span>
                  </span>
                </td>
                {[r.ap50_95, r.precision, r.recall, r.f1, r.prediction_count, r.ground_truth_count].map((v, i) => (
                  <td key={i} className="num px-3 py-2 text-right">{num(v)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollFade>
    </section>
  )
}
