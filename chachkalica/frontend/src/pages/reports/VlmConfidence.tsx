import { useMemo, useState } from "react"
import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, XAxis, YAxis } from "recharts"
import { tickFmt, ZoomFrame } from "@/components/visual/zoom"
import { useRechartsZoom } from "@/components/visual/zoomRecharts"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { ScrollFade } from "@/components/data/ScrollFade"
import { Button } from "@/components/ui/button"
import { num } from "@/lib/format"
import { cn } from "@/lib/utils"
import type { VlmConfidence as Conf, VlmSweep } from "./rpApi"
import { Note } from "./rpUi"

const CURVE: ChartConfig = {
  precision: { label: "Precision", color: "var(--chart-2)" },
  recall: { label: "Recall", color: "var(--chart-3)" },
  f1: { label: "F1", color: "var(--chart-1)" },
}

const ALERT = "__alert__"

const POINTS: [string, string][] = [
  ["p_at_r95", "Precision @ recall ≥ 95%"], ["p_at_r90", "Precision @ recall ≥ 90%"],
  ["r_at_p95", "Recall @ precision ≥ 95%"], ["r_at_p90", "Recall @ precision ≥ 90%"],
  ["r_at_p100", "Recall @ 0 false positives"],
]

/** A threshold as people read it: 0.42, or 2e-5 below the linear range. */
export function fmtT(t: number | null | undefined) {
  if (t == null) return "—"
  if (t === 0) return "0"
  return t < 0.01 ? t.toExponential(0).replace("e-", "e−") : t.toFixed(2)
}

/** Index of the last sampled threshold at or below ``t``. */
function nearest(ts: number[], t: number) {
  let i = 0
  while (i + 1 < ts.length && ts[i + 1] <= t + 1e-12) i++
  return i
}

/**
 * A confidence-scored VLM run, laid out like a base eval: the headline strip
 * (mAP, P/R/F1 at the run's threshold, best F1), a P/R/F1-vs-confidence
 * explorer with a slider, and the by-class table with AP. The slider only
 * re-reads the stored curves; "Use as threshold" re-grades the run at it.
 */
export function VlmConfidence({ conf, onThreshold, busy }: { conf: Conf; onThreshold: (t: number) => void; busy: boolean }) {
  const single = conf.per_class.length === 1
  const [scope, setScope] = useState(single ? conf.per_class[0].name : ALERT)
  const sweep: VlmSweep | null = scope === ALERT ? conf.alert : conf.per_class.find((c) => c.name === scope) ?? null
  const ts = sweep?.curve.t ?? []
  const [step, setStep] = useState(() => nearest(ts, conf.threshold))

  const curve = useMemo(() => {
    if (!sweep) return []
    return sweep.curve.t.map((t, i) => ({ conf: t, precision: sweep.curve.p[i], recall: sweep.curve.r[i], f1: sweep.curve.f1[i] }))
  }, [sweep])
  const zoom = useRechartsZoom(curve, { x: "conf", y: ["precision", "recall", "f1"], yBounds: [0, 1] })
  const at = curve[Math.min(step, curve.length - 1)]
  const tp = sweep && at?.recall != null ? Math.round(at.recall * sweep.positives) : null
  const fp = tp != null && at?.precision ? Math.round(tp / at.precision - tp) : tp != null ? 0 : null
  const headline = conf.alert
  const best = sweep?.best

  const cells: [string, number | null | undefined, boolean][] = [
    ["mAP", conf.map, true],
    ["Precision", headline?.precision, true],
    ["Recall", headline?.recall, true],
    ["F1", headline?.f1, true],
    ["Best F1", headline?.best.f1, true],
    ["ROC AUC", headline?.auc, true],
    ["Images", conf.images, false],
    ["With a class", headline?.positives, false],
  ]

  return (
    <section aria-label="Confidence" className="flex flex-col gap-4">
      <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-4 xl:grid-cols-8">
        {cells.map(([label, v, ratio]) => (
          <div key={label} className="bg-graphite-900 px-4 py-3">
            <dt className="label text-[12px] font-bold uppercase tracking-[0.06em] text-muted-foreground">
              {label}
              {label === "Best F1" && headline?.best.threshold != null && <span className="ml-1 normal-case tracking-normal text-graphite-400">@{fmtT(headline.best.threshold)}</span>}
            </dt>
            <dd className="num mt-0.5 text-[20px]">{num(v)}</dd>
            {ratio && typeof v === "number" && (
              <span aria-hidden className="mt-1.5 block h-1 rounded-full bg-graphite-800">
                <span className="block h-full rounded-full bg-fluoro" style={{ width: `${v * 100}%` }} />
              </span>
            )}
          </div>
        ))}
      </dl>
      {headline?.points && (
        <dl className="-mt-2 grid grid-cols-2 gap-px overflow-hidden rounded-md border border-graphite-800 bg-graphite-800 sm:grid-cols-5">
          {POINTS.map(([key, label]) => {
            const v = headline.points?.[key]
            const c = headline.points?.[`${key}_conf`]
            return (
              <div key={key} className="bg-graphite-900 px-4 py-2.5">
                <dt className="label text-[11.5px] font-bold uppercase tracking-[0.06em] text-muted-foreground">{label}</dt>
                <dd className="mt-0.5 flex items-baseline gap-1.5">
                  <span className="num text-[17px]">{v == null ? "n/r" : v.toFixed(3)}</span>
                  {v != null && c != null && <span className="num text-[12px] text-graphite-400">@{fmtT(c)}</span>}
                </dd>
              </div>
            )
          })}
        </dl>
      )}
      <Note className="mt-0">
        Precision, recall and F1 are at the run's threshold of <span className="num">{fmtT(conf.threshold)}</span>, image level: an image counts
        as positive when any class is labeled, and its score is its highest class P(yes). mAP is the mean per-class AP over the full confidence
        sweep. It sits beside a detector's mAP50, but the VLM is scored per image, not per box. The curve points are searched over every
        answer's score, with the threshold that reaches each after the @; n/r means that floor is never reached.
      </Note>

      {sweep && at && (
        <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-3 pt-3">
          <figcaption className="mb-1 flex flex-wrap items-center gap-x-3 gap-y-1 px-1">
            <span className="label text-[13.5px] font-bold uppercase tracking-[0.05em]">Confidence explorer</span>
            {!single && (
              <select value={scope} onChange={(e) => setScope(e.target.value)} aria-label="Curve for"
                className="h-7 rounded-md border border-graphite-700 bg-graphite-900 px-2 text-[12.5px]">
                <option value={ALERT}>any class (alert)</option>
                {conf.per_class.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
              </select>
            )}
            <span className="text-[12px] text-muted-foreground">drag the slider to read the run at any confidence, no rerun · log-spaced below 0.01, where a VLM's P(yes) usually lives</span>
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
                <XAxis dataKey="conf" type="category" tickLine={false} axisLine={false} interval="preserveStartEnd" minTickGap={18}
                  tick={{ fill: "var(--graphite-400)", fontSize: 11, fontFamily: "JetBrains Mono" }} tickFormatter={(v: number) => fmtT(v)} />
                <YAxis domain={zoom.yDomain ?? [0, 1]} tickLine={false} axisLine={false} width={44} allowDataOverflow={zoom.zoomed}
                  tick={{ fill: "var(--graphite-400)", fontSize: 11, fontFamily: "JetBrains Mono" }} tickFormatter={zoom.yDomain ? tickFmt(zoom.yDomain[1] - zoom.yDomain[0]) : (v: number) => v.toFixed(2)} />
                <ChartTooltip content={<ChartTooltipContent labelFormatter={(_, p) => `P(yes) ≥ ${fmtT(Number(p?.[0]?.payload?.conf ?? 0))}`} />} />
                {at && <ReferenceLine x={at.conf} stroke="var(--tape)" strokeWidth={2} />}
                {best?.threshold != null && best.f1 != null && (
                  <ReferenceDot x={ts[nearest(ts, best.threshold)]} y={best.f1} r={5} fill="var(--chart-1)" stroke="var(--graphite-900)" strokeWidth={2}
                    label={{ value: `best F1 @ ${fmtT(best.threshold)}`, position: "top", fill: "var(--graphite-200)", fontSize: 11 }} />
                )}
                {Object.keys(CURVE).map((k) => (
                  <Line key={k} dataKey={k} type="monotone" stroke={`var(--color-${k})`} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
                ))}
                {zoom.area}
              </LineChart>
            </ChartContainer>
          </ZoomFrame>
          <div className="mt-2 flex flex-wrap items-center gap-4 px-1">
            <label className="flex min-w-60 flex-1 items-center gap-3 text-[12.5px] text-muted-foreground">
              <span className="label font-bold uppercase tracking-[0.05em]">Confidence</span>
              <input type="range" min={0} max={Math.max(0, ts.length - 1)} value={step} onChange={(e) => setStep(Number(e.target.value))}
                className="h-1.5 flex-1 cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]" aria-label="Confidence threshold"
                aria-valuetext={fmtT(at?.conf)} />
              <span className="num w-12 text-right text-[14px] text-foreground">{fmtT(at?.conf)}</span>
            </label>
            {best?.threshold != null && (
              <button onClick={() => setStep(nearest(ts, best.threshold!))} className="text-[12.5px] text-graphite-200 underline underline-offset-4 hover:text-foreground">
                Jump to best F1
              </button>
            )}
            <Button size="sm" variant="outline" disabled={busy || !at || at.conf === conf.threshold} onClick={() => at && onThreshold(at.conf)}
              title="Re-grade the run at this threshold: the answers, matches and headline numbers follow it">
              Use {fmtT(at?.conf)} as the run's threshold
            </Button>
            {best?.threshold != null && best.threshold !== conf.threshold && (
              <Button size="sm" disabled={busy} onClick={() => onThreshold(best.threshold!)}
                title="The exact score that maximises F1, searched over every answer, not just the plotted points">
                Use best F1 ({fmtT(best.threshold)})
              </Button>
            )}
          </div>
          <dl className="mt-3 grid grid-cols-3 gap-px overflow-hidden rounded-md bg-graphite-800 sm:grid-cols-6">
            {([["Precision", at.precision], ["Recall", at.recall], ["F1", at.f1], ["True pos.", tp], ["False pos.", fp], ["Missed", tp != null ? sweep.positives - tp : null]] as const).map(([l, v], i) => (
              <div key={l} className="bg-graphite-950 px-3 py-2">
                <dt className="text-[11.5px] text-muted-foreground">{l}</dt>
                <dd className="num text-[16px]">{v == null ? "—" : i < 3 ? v.toFixed(3) : v.toLocaleString()}</dd>
              </div>
            ))}
          </dl>
        </figure>
      )}

      <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-4 pb-3 pt-3">
        <figcaption className="label mb-2 text-[13.5px] font-bold uppercase tracking-[0.05em]">By class</figcaption>
        <ScrollFade>
          <table className="w-full whitespace-nowrap text-[13px]">
            <thead className="text-left">
              <tr>
                {["Class", "AP", "ROC AUC", "Precision", "Recall", "F1", "Best F1", "@conf", "Labeled", "Not labeled", "No yes/no"].map((h, i) => (
                  <th key={h} className={cn("label px-2 pb-1.5 text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400", i > 0 && "text-right")}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {conf.per_class.map((c) => (
                <tr key={c.name} className="border-t border-graphite-850">
                  <td className="px-2 py-1.5 font-medium">{c.name}</td>
                  {[c.ap, c.auc, c.precision, c.recall, c.f1, c.best.f1].map((v, i) => (
                    <td key={i} className="px-2 py-1.5 text-right">
                      <span className="inline-flex items-center gap-2">
                        <span aria-hidden className="h-1.5 w-12 rounded-full bg-graphite-800">
                          <span className="block h-full rounded-full" style={{ width: `${(v ?? 0) * 100}%`, background: i < 2 ? "var(--fluoro)" : "var(--graphite-400)" }} />
                        </span>
                        <span className="num">{num(v)}</span>
                      </span>
                    </td>
                  ))}
                  <td className="num px-2 py-1.5 text-right text-graphite-200">{fmtT(c.best.threshold)}</td>
                  <td className="num px-2 py-1.5 text-right">{c.positives.toLocaleString()}</td>
                  <td className="num px-2 py-1.5 text-right">{c.negatives.toLocaleString()}</td>
                  <td className={cn("num px-2 py-1.5 text-right", c.unscored ? "text-state-warn" : "text-graphite-400")}>{c.unscored.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </ScrollFade>
        <Note>
          <em>No yes/no</em> counts answers with no yes or no token in them. Those are scored 0, as not claimed. A class with no negatives has
          no ROC AUC, and its precision cannot fall: score the dataset's unlabeled images as negatives if that is where its negatives are.
        </Note>
      </figure>
    </section>
  )
}
