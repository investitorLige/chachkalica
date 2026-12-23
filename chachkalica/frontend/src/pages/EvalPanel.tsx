import { useMemo, useState } from "react"
import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, XAxis, YAxis } from "recharts"
import { tickFmt, ZoomFrame } from "@/components/visual/zoom"
import { useRechartsZoom } from "@/components/visual/zoomRecharts"
import { num } from "@/lib/format"
import { cn } from "@/lib/utils"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { ScrollFade } from "@/components/data/ScrollFade"
import { seq, seqInk } from "@/components/visual/scales"

type ConfusionData = {
  labels: string[]
  background_index: number
  iou_threshold: number
  floor: number
  matched: [number, number, number, number][] // truth, predicted, bucket 0-100, count
  false_positives: [number, number, number][] // predicted, bucket, count
  misses: number[]
}
type PerClass = { class_name?: string; ap50?: number; ap50_95?: number; precision?: number; recall?: number; f1?: number; prediction_count?: number; ground_truth_count?: number }
export type EvalMetrics = {
  map50?: number; map50_95?: number; precision?: number; recall?: number; f1?: number
  num_images?: number; num_targets?: number; num_predictions?: number; eval_seconds?: number
  f1_confidence?: number; per_class?: Record<string, PerClass>
  confusion_matrix_data?: ConfusionData
}

/**
 * Rebuild the confusion matrix at any confidence from the eval's stored event
 * histogram (friendy_chachkalica/metrics.py `_confusion_matrix_data`): matches
 * at or above the threshold stay on matrix[truth][pred], matches below become
 * misses, false positives below vanish, never-claimed truths are misses.
 */
function atThreshold(d: ConfusionData, bucket: number) {
  const k = d.labels.length
  const bg = k
  const m = Array.from({ length: k + 1 }, () => Array(k + 1).fill(0) as number[])
  for (const [t, p, b, n] of d.matched) {
    if (b >= bucket) m[t][p] += n
    else m[t][bg] += n
  }
  for (const [p, b, n] of d.false_positives) if (b >= bucket) m[bg][p] += n
  d.misses.forEach((n, t) => { m[t][bg] += n })
  // TP: diagonal. FN: off-diagonal in a truth row (wrong class or missed).
  // FP: off-diagonal in a predicted column (wrong class or false alarm).
  let tp = 0, fp = 0, fn = 0
  for (let i = 0; i < k; i++) {
    tp += m[i][i]
    for (let j = 0; j <= k; j++) if (j !== i) fn += m[i][j]
  }
  for (let j = 0; j < k; j++) for (let i = 0; i <= k; i++) if (i !== j) fp += m[i][j]
  const precision = tp + fp ? tp / (tp + fp) : 0
  const recall = tp + fn ? tp / (tp + fn) : 0
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0
  return { matrix: m, tp, fp, fn, precision, recall, f1 }
}

const CURVE: ChartConfig = {
  precision: { label: "Precision", color: "var(--chart-2)" },
  recall: { label: "Recall", color: "var(--chart-3)" },
  f1: { label: "F1", color: "var(--chart-1)" },
}

export function EvalPanel({ metrics }: { metrics: EvalMetrics }) {
  const data = metrics.confusion_matrix_data
  const floorBucket = data ? Math.max(1, Math.round(data.floor * 100)) : 1
  const [bucket, setBucket] = useState(() => Math.round((metrics.f1_confidence ?? 0.25) * 100))

  const curve = useMemo(() => {
    if (!data) return []
    const out = []
    for (let b = floorBucket; b <= 99; b++) {
      const r = atThreshold(data, b)
      out.push({ conf: b / 100, precision: r.precision, recall: r.recall, f1: r.f1 })
    }
    return out
  }, [data, floorBucket])
  const best = curve.reduce<(typeof curve)[number] | null>((a, c) => (!a || c.f1 > a.f1 ? c : a), null)
  const now = data ? atThreshold(data, bucket) : null
  const zoom = useRechartsZoom(curve, { x: "conf", y: ["precision", "recall", "f1"], yBounds: [0, 1] })
  const classes = Object.values(metrics.per_class ?? {})

  return (
    <section aria-label="Eval results" className="mb-8 flex flex-col gap-4">
      <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-4 xl:grid-cols-8">
        {[
          ["mAP50", metrics.map50, true], ["mAP50–95", metrics.map50_95, true], ["Precision", metrics.precision, true],
          ["Recall", metrics.recall, true], ["F1", metrics.f1, true],
          ["Images", metrics.num_images, false], ["Targets", metrics.num_targets, false], ["Predictions", metrics.num_predictions, false],
        ].map(([label, v, ratio]) => (
          <div key={label as string} className="bg-graphite-900 px-4 py-3">
            <dt className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{label as string}</dt>
            <dd className="num mt-0.5 text-[20px]">{num(v)}</dd>
            {ratio && typeof v === "number" && (
              <span aria-hidden className="mt-1.5 block h-1 rounded-full bg-graphite-800">
                <span className="block h-full rounded-full bg-fluoro" style={{ width: `${v * 100}%` }} />
              </span>
            )}
          </div>
        ))}
      </dl>

      {data && now && (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
          <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-3 pt-3">
            <figcaption className="mb-1 flex flex-wrap items-center gap-x-3 gap-y-1 px-1">
              <span className="label text-[13.5px] font-bold uppercase tracking-[0.05em]">Confidence explorer</span>
              <span className="text-[12px] text-muted-foreground">drag to re-score this eval at any confidence, no rerun</span>
              <span className="ml-auto flex gap-3">
                {Object.entries(CURVE).map(([k, c]) => (
                  <span key={k} className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
                    <span aria-hidden className="h-0.5 w-3 rounded-full" style={{ background: c.color }} />{c.label}
                  </span>
                ))}
              </span>
            </figcaption>
            <ZoomFrame zoomed={zoom.zoomed} onReset={zoom.reset}>
            <ChartContainer config={CURVE} className="aspect-auto h-56 w-full">
              <LineChart data={zoom.view} margin={{ top: 8, right: 12, bottom: 0, left: 0 }} {...zoom.chartProps}>
                <CartesianGrid vertical={false} stroke="var(--graphite-800)" />
                <XAxis dataKey="conf" type="number" domain={zoom.xDomain ?? [data.floor, 0.99]} tickLine={false} axisLine={false}
                  tick={{ fill: "var(--graphite-400)", fontSize: 11, fontFamily: "JetBrains Mono" }} tickFormatter={zoom.xDomain ? tickFmt(zoom.xDomain[1] - zoom.xDomain[0], 1) : (v: number) => v.toFixed(1)} />
                <YAxis domain={zoom.yDomain ?? [0, 1]} tickLine={false} axisLine={false} width={44} allowDataOverflow={zoom.zoomed}
                  tick={{ fill: "var(--graphite-400)", fontSize: 11, fontFamily: "JetBrains Mono" }} tickFormatter={zoom.yDomain ? tickFmt(zoom.yDomain[1] - zoom.yDomain[0]) : (v: number) => v.toFixed(2)} />
                <ChartTooltip content={<ChartTooltipContent labelFormatter={(_, p) => `Confidence ${Number(p?.[0]?.payload?.conf ?? 0).toFixed(2)}`} />} />
                <ReferenceLine x={bucket / 100} stroke="var(--tape)" strokeWidth={2} />
                {best && <ReferenceDot x={best.conf} y={best.f1} r={5} fill="var(--chart-1)" stroke="var(--graphite-900)" strokeWidth={2}
                  label={{ value: `best F1 @ ${best.conf.toFixed(2)}`, position: "top", fill: "var(--graphite-200)", fontSize: 11 }} />}
                {Object.keys(CURVE).map((k) => (
                  <Line key={k} dataKey={k} type="monotone" stroke={`var(--color-${k})`} strokeWidth={2} dot={false} isAnimationActive={false} />
                ))}
                {zoom.area}
              </LineChart>
            </ChartContainer>
            </ZoomFrame>
            <div className="mt-2 flex flex-wrap items-center gap-4 px-1">
              <label className="flex min-w-60 flex-1 items-center gap-3 text-[12.5px] text-muted-foreground">
                <span className="label font-bold uppercase tracking-[0.05em]">Confidence</span>
                <input type="range" min={floorBucket} max={99} value={bucket} onChange={(e) => setBucket(Number(e.target.value))}
                  className="h-1.5 flex-1 cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]" aria-label="Confidence threshold" />
                <span className="num w-10 text-right text-[14px] text-foreground">{(bucket / 100).toFixed(2)}</span>
              </label>
              {best && (
                <button onClick={() => setBucket(Math.round(best.conf * 100))} className="text-[12.5px] text-graphite-200 underline underline-offset-4 hover:text-foreground">
                  Jump to best F1
                </button>
              )}
            </div>
            <dl className="mt-3 grid grid-cols-3 gap-px overflow-hidden rounded-md bg-graphite-800 sm:grid-cols-6">
              {[["Precision", now.precision.toFixed(3)], ["Recall", now.recall.toFixed(3)], ["F1", now.f1.toFixed(3)],
                ["True pos.", now.tp], ["False pos.", now.fp], ["Missed", now.fn]].map(([l, v]) => (
                <div key={l as string} className="bg-graphite-950 px-3 py-2">
                  <dt className="text-[11.5px] text-muted-foreground">{l}</dt>
                  <dd className="num text-[16px]">{typeof v === "number" ? v.toLocaleString() : v}</dd>
                </div>
              ))}
            </dl>
          </figure>

          <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-4 pb-3 pt-3">
            <figcaption className="mb-2 flex items-baseline gap-3">
              <span className="label text-[13.5px] font-bold uppercase tracking-[0.05em]">Confusion at {(bucket / 100).toFixed(2)}</span>
              <span className="text-[12px] text-muted-foreground">IoU {data.iou_threshold} · shade = share of the row</span>
            </figcaption>
            <ConfusionMatrix labels={data.labels} matrix={now.matrix} />
          </figure>
        </div>
      )}

      {classes.length > 0 && (
        <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-4 pb-3 pt-3">
          <figcaption className="label mb-2 text-[13.5px] font-bold uppercase tracking-[0.05em]">By class</figcaption>
          <ScrollFade>
            <table className="w-full whitespace-nowrap text-[13px]">
              <thead className="text-left">
                <tr>
                  {["Class", "AP50", "AP50–95", "Precision", "Recall", "F1", "Predicted", "Truth"].map((h, i) => (
                    <th key={h} className={cn("label px-2 pb-1.5 text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400", i > 0 && "text-right")}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {classes.map((c) => (
                  <tr key={c.class_name} className="border-t border-graphite-850">
                    <td className="px-2 py-1.5 font-medium">{c.class_name}</td>
                    {[c.ap50, c.ap50_95, c.precision, c.recall, c.f1].map((v, i) => (
                      <td key={i} className="px-2 py-1.5 text-right">
                        <span className="inline-flex items-center gap-2">
                          <span aria-hidden className="h-1.5 w-12 rounded-full bg-graphite-800">
                            <span className="block h-full rounded-full" style={{ width: `${(v ?? 0) * 100}%`, background: i < 2 ? "var(--fluoro)" : "var(--graphite-400)" }} />
                          </span>
                          <span className="num">{num(v)}</span>
                        </span>
                      </td>
                    ))}
                    <td className="num px-2 py-1.5 text-right">{num(c.prediction_count)}</td>
                    <td className="num px-2 py-1.5 text-right">{num(c.ground_truth_count)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollFade>
        </figure>
      )}
    </section>
  )
}

function ConfusionMatrix({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const names = [...labels, "background"]
  return (
    <ScrollFade>
      <table className="border-separate border-spacing-[2px] text-[12px]">
        <thead>
          <tr>
            <th className="text-right text-[11px] font-normal text-muted-foreground">truth ↓ · predicted →</th>
            {names.map((n) => <th key={n} scope="col" className="min-w-16 px-1 pb-1 text-center font-normal text-graphite-200">{n === "background" ? "missed" : n}</th>)}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1
            return (
              <tr key={i}>
                <th scope="row" className="pr-2 text-right font-normal text-graphite-200">{names[i] === "background" ? "background (false alarms)" : names[i]}</th>
                {row.map((v, j) => {
                  const share = v / total
                  const isBgBg = i === names.length - 1 && j === names.length - 1
                  const good = i === j && !isBgBg
                  return (
                    <td key={j}
                      className={cn("num h-12 min-w-16 rounded-[3px] px-2 text-center", isBgBg && "bg-transparent")}
                      style={isBgBg ? undefined : { background: v ? (good ? seq(share) : `color-mix(in oklch, var(--state-err) ${Math.round(15 + share * 70)}%, var(--graphite-850))`) : "var(--graphite-850)", color: good ? seqInk(share) : "var(--graphite-50)" }}
                      title={isBgBg ? undefined : `${v.toLocaleString()} (${Math.round(share * 100)}% of the row)`}
                    >
                      {isBgBg ? "" : v.toLocaleString()}
                    </td>
                  )
                })}
              </tr>
            )
          })}
        </tbody>
      </table>
    </ScrollFade>
  )
}
