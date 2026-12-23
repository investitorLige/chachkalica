import { useMemo, useState } from "react"
import { Link } from "react-router"
import { useQuery } from "@tanstack/react-query"
import { ChevronDown, ChevronRight, Images } from "lucide-react"
import { num } from "@/lib/format"
import { cn } from "@/lib/utils"
import { ScrollFade } from "@/components/data/ScrollFade"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { seq, seqInk } from "@/components/visual/scales"
import { fmtX } from "@/pages/tags/taApi"
import {
  SERIES, tagCompare, type Cell, type Column, type CompareConfidence, type CompareMeasure, type CompareTag, type CompareTags,
  type ConfusionCard, type ConfusionData,
} from "./evApi"
import { LineSvg, SeriesLegend } from "./LineSvg"

export function Section({ title, note, aside, children, id }: { title: string; note?: React.ReactNode; aside?: React.ReactNode; children: React.ReactNode; id?: string }) {
  return (
    <section aria-label={title} id={id}>
      <div className="mb-2.5 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="label text-[17px] font-bold uppercase tracking-[0.03em]">{title}</h2>
        {note && <span className="max-w-[90ch] text-[12.5px] text-muted-foreground">{note}</span>}
        {aside && <span className="ml-auto">{aside}</span>}
      </div>
      {children}
    </section>
  )
}

/** A section that loads nothing until it is opened (each column parses its match table). */
export function Collapsible({ title, note, defaultOpen = false, children }: { title: string; note: React.ReactNode; defaultOpen?: boolean; children: React.ReactNode }) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <section aria-label={title} className="rounded-md border border-graphite-800">
      <button onClick={() => setOpen((v) => !v)} aria-expanded={open}
        className="flex w-full items-center gap-2 px-4 py-3 text-left hover:bg-graphite-900">
        {open ? <ChevronDown className="size-4 text-muted-foreground" /> : <ChevronRight className="size-4 text-muted-foreground" />}
        <h2 className="label text-[17px] font-bold uppercase tracking-[0.03em]">{title}</h2>
        {!open && <span className="text-[12px] text-muted-foreground">loaded on demand</span>}
      </button>
      {open && (
        <div className="border-t border-graphite-800 px-4 pb-4 pt-3">
          <p className="mb-3 max-w-[100ch] text-[12.5px] leading-relaxed text-muted-foreground">{note}</p>
          {children}
        </div>
      )}
    </section>
  )
}

export function ColumnHead({ c }: { c: Column }) {
  return (
    <span className="flex flex-col items-end gap-0.5 normal-case tracking-normal">
      <span className="text-[13px] font-semibold text-foreground">{c.model}</span>
      <span className="text-[11px] font-normal text-muted-foreground">{c.arch} · on {c.dataset}</span>
      {c.evaluated_at && <span className="num text-[10.5px] font-normal text-muted-foreground">evaluated {c.evaluated_at.replace("T", " ")}</span>}
    </span>
  )
}

function ValueCell({ cell, ratio }: { cell: Cell; ratio?: boolean }) {
  if (cell.value == null) return <td className="px-3 py-2 text-right text-muted-foreground">—</td>
  return (
    <td className={cn("px-3 py-2 text-right", cell.is_best && "bg-graphite-850")}>
      <span className="inline-flex items-center justify-end gap-2">
        {ratio && (
          <span aria-hidden className="h-1.5 w-14 rounded-full bg-graphite-800">
            <span className={cn("block h-full rounded-full", cell.is_best ? "bg-fluoro" : "bg-graphite-400")} style={{ width: `${Math.min(1, Math.max(0, cell.value)) * 100}%` }} />
          </span>
        )}
        <span className={cn("num", cell.is_best && "font-semibold text-fluoro")}>{cell.value.toFixed(4)}</span>
        {cell.is_best && <span className="sr-only">(best)</span>}
      </span>
    </td>
  )
}

const RATIO_ROWS = new Set(["mAP@50", "mAP@50-95", "Precision", "Recall", "F1"])

export function OverallTable({ columns, rows }: { columns: Column[]; rows: { label: string; cells: Cell[] }[] }) {
  return (
    <ScrollFade>
      <table className="w-full whitespace-nowrap text-[13px]">
        <thead className="bg-graphite-900">
          <tr>
            <th className="label px-3 py-2 text-left text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400">Metric</th>
            {columns.map((c) => <th key={String(c.id)} className="label px-3 py-2 text-right align-bottom text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400"><ColumnHead c={c} /></th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label} className="border-t border-graphite-850">
              <td className="px-3 py-2 font-medium">{r.label}</td>
              {r.cells.map((cell, i) => <ValueCell key={i} cell={cell} ratio={RATIO_ROWS.has(r.label)} />)}
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollFade>
  )
}

export function ClassApTable({ columns, rows }: { columns: Column[]; rows: { class_name: string; ap50: Cell[]; ap50_95: Cell[] }[] }) {
  return (
    <ScrollFade>
      <table className="w-full whitespace-nowrap text-[13px]">
        <thead className="bg-graphite-900">
          <tr>
            <th className="label px-3 py-2 text-left text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400">Class</th>
            <th className="label px-3 py-2 text-left text-[12px] font-semibold uppercase tracking-[0.04em] text-graphite-400">Metric</th>
            {columns.map((c) => <th key={String(c.id)} className="px-3 py-2 text-right text-[12.5px] font-semibold">{c.model}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <FragmentRows key={r.class_name} r={r} />
          ))}
        </tbody>
      </table>
    </ScrollFade>
  )
}

function FragmentRows({ r }: { r: { class_name: string; ap50: Cell[]; ap50_95: Cell[] } }) {
  return (
    <>
      <tr className="border-t border-graphite-800">
        <td rowSpan={2} className="px-3 py-2 align-top font-medium">{r.class_name}</td>
        <td className="px-3 py-1.5 text-muted-foreground">AP@50</td>
        {r.ap50.map((c, i) => <ValueCell key={i} cell={c} ratio />)}
      </tr>
      <tr>
        <td className="px-3 py-1.5 text-muted-foreground">AP@50-95</td>
        {r.ap50_95.map((c, i) => <ValueCell key={i} cell={c} ratio />)}
      </tr>
    </>
  )
}

/** Per-eval links: the worst images and Tag analytics, both console pages. */
export function EvalLinks({ columns }: { columns: Column[] }) {
  return (
    <ul className="divide-y divide-graphite-850 rounded-md border border-graphite-800">
      {columns.map((c) => (
        <li key={String(c.id)} className="flex flex-wrap items-center gap-x-3 gap-y-2 px-4 py-2.5">
          <span className="font-medium">{c.model}</span>
          <span className="text-[12px] text-muted-foreground">{c.arch} · on {c.dataset} · {c.kind} eval <span className="num">#{c.orig_id}</span></span>
          <span className="ml-auto flex flex-wrap items-center gap-2">
            {c.console_hard_images
              ? <Button size="sm" variant="outline" asChild><Link to={c.console_hard_images}><Images className="size-3.5" /> Worst images</Link></Button>
              : <span className="text-[12px] text-muted-foreground">no worst-images artifact</span>}
            {c.console_tag_analytics
              ? <Button size="sm" variant="outline" asChild><Link to={c.console_tag_analytics}>Tag analytics</Link></Button>
              : <span className="text-[12px] text-muted-foreground">{c.tag_analytics_note}</span>}
          </span>
        </li>
      ))}
    </ul>
  )
}

// ── confusion matrices ──

/** Mirrors eval_analytics' client rebuild: matches below the cut become misses, FPs below vanish. */
function atThreshold(d: ConfusionData, threshold: number) {
  const bg = d.background_index
  const m = Array.from({ length: bg + 1 }, () => Array(bg + 1).fill(0) as number[])
  const cut = Math.max(0, Math.min(100, Math.round(threshold * 100)))
  for (const [t, p, b, n] of d.matched) { if (b >= cut) m[t][p] += n; else m[t][bg] += n }
  for (const [p, b, n] of d.false_positives) if (b >= cut) m[bg][p] += n
  d.misses.forEach((n, t) => { m[t][bg] += n })
  return m
}

function ConfusionCardView({ cm }: { cm: ConfusionCard }) {
  const d = cm.interactive
  const [t, setT] = useState(cm.conf_threshold ?? 0.25)
  const matrix = useMemo(() => d ? atThreshold(d, t) : cm.rows.map((r) => r.cells.map((c) => c.value)), [d, t, cm.rows])
  const axis = d ? [...d.labels, "background"] : cm.axis
  const bg = d ? d.background_index : cm.rows.findIndex((r) => r.is_background)
  return (
    <figure className="min-w-0 rounded-md border border-graphite-800 bg-graphite-900 px-4 pb-3 pt-3">
      <figcaption className="mb-2">
        <span className="font-semibold">{cm.model}</span> <span className="text-[12px] text-muted-foreground">{cm.arch} · on {cm.dataset}</span>
      </figcaption>
      {d && (
        <label className="mb-2 flex items-center gap-3 text-[12.5px] text-muted-foreground">
          <span className="label font-bold uppercase tracking-[0.05em]">Confidence</span>
          <input type="range" min={d.floor} max={0.99} step={0.01} value={t} onChange={(e) => setT(Number(e.target.value))}
            className="h-1.5 flex-1 cursor-pointer appearance-none rounded-full bg-graphite-700 accent-[var(--fluoro)]" aria-label={`Confidence threshold for ${cm.model}`} />
          <span className="num w-10 text-right text-[14px] text-foreground">{t.toFixed(2)}</span>
        </label>
      )}
      <ScrollFade>
        <table className="border-separate border-spacing-[2px] text-[12px]">
          <thead>
            <tr>
              <th className="text-right text-[11px] font-normal text-muted-foreground">truth ↓ · pred →</th>
              {axis.map((n, j) => <th key={j} scope="col" className="min-w-14 px-1 pb-1 text-center font-normal text-graphite-200">{j === bg ? "missed" : n}</th>)}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => {
              const total = row.reduce((a, b) => a + b, 0) || 1
              return (
                <tr key={i}>
                  <th scope="row" className="pr-2 text-right font-normal text-graphite-200">{i === bg ? "background (false alarms)" : axis[i]}</th>
                  {row.map((v, j) => {
                    const share = v / total
                    const bgbg = i === bg && j === bg
                    const good = i === j && !bgbg
                    return (
                      <td key={j} className={cn("num h-10 min-w-14 rounded-[3px] px-2 text-center", bgbg && "bg-transparent")}
                        style={bgbg ? undefined : { background: v ? (good ? seq(share) : `color-mix(in oklch, var(--state-err) ${Math.round(15 + share * 70)}%, var(--graphite-850))`) : "var(--graphite-850)", color: good ? seqInk(share) : "var(--graphite-50)" }}
                        title={bgbg ? undefined : `${v.toLocaleString()} (${Math.round(share * 100)}% of the row)`}>
                        {bgbg ? "" : v.toLocaleString()}
                      </td>
                    )
                  })}
                </tr>
              )
            })}
          </tbody>
        </table>
      </ScrollFade>
      {cm.iou_threshold != null && (
        <p className="mt-1.5 text-[11.5px] text-muted-foreground">Matched at IoU ≥ <span className="num">{cm.iou_threshold}</span>{(d || cm.conf_threshold != null) && <>, confidence ≥ <span className="num">{(d ? t : cm.conf_threshold!).toFixed(2)}</span></>}.</p>
      )}
    </figure>
  )
}

export function ConfusionSection({ matrices }: { matrices: ConfusionCard[] }) {
  if (!matrices.length) return null
  return (
    <Section title="Confusion matrix" note="Rows are ground truth, columns predictions, so the diagonal is correct detections. The background row counts false alarms and the missed column missed objects. Shade is the share of the row.">
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
        {matrices.map((cm) => <ConfusionCardView key={String(cm.id)} cm={cm} />)}
      </div>
    </Section>
  )
}

// ── curves (lazy) ──

const MAX_SERIES = SERIES.length

export function CurvesSection({ url, tokens, defaultOpen }: { url: string; tokens: string; defaultOpen?: boolean }) {
  return (
    <Collapsible title="Curves" defaultOpen={defaultOpen}
      note={<>The same evals as continuous curves instead of one number each: every confidence threshold at once, and any measured tag along its own raw axis. That axis is the same for every eval (a 5%-of-frame box is a 5%-of-frame box on any dataset), so unlike the per-tag table, nothing here was cut per dataset.</>}>
      <Curves url={url} tokens={tokens} />
    </Collapsible>
  )
}

function Curves({ url, tokens }: { url: string; tokens: string }) {
  const [metric, setMetric] = useState<"f1" | "precision" | "recall">("f1")
  const conf = useQuery({ queryKey: ["ev-cmp-conf", url, tokens], queryFn: () => tagCompare<CompareConfidence>(url, tokens, { mode: "confidence" }), staleTime: 300_000 })
  const tags = useQuery({ queryKey: ["ev-cmp-tags", url, tokens], queryFn: () => tagCompare<CompareTags>(url, tokens, { mode: "tags" }), staleTime: 300_000 })
  const series = (conf.data?.series ?? []).slice(0, MAX_SERIES)
  const confSeries = series.map((s, i) => ({
    label: s.label, color: SERIES[i],
    pts: s.thresholds.map((x, j) => ({ x, y: s[metric][j] })),
    marker: { x: s.score_threshold, y: s.operating[metric] },
  }))
  const prSeries = series.map((s, i) => ({
    label: s.label, color: SERIES[i],
    pts: s.thresholds.map((_, j) => ({ x: s.recall[j] ?? 0, y: s.recall[j] == null ? null : s.precision[j] })).sort((a, b) => a.x - b.x),
    marker: s.operating.recall != null ? { x: s.operating.recall, y: s.operating.precision } : undefined,
  }))
  const more = (conf.data?.series.length ?? 0) > MAX_SERIES
  return (
    <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
      <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-3">
        <figcaption className="mb-1 flex flex-wrap items-center gap-3 px-1">
          <span className="label text-[13px] font-bold uppercase tracking-[0.05em]">Across confidence</span>
          <select value={metric} onChange={(e) => setMetric(e.target.value as typeof metric)} aria-label="Metric"
            className="ml-auto h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12px]">
            <option value="f1">F1</option><option value="precision">precision</option><option value="recall">recall</option>
          </select>
        </figcaption>
        <p className="mb-1 px-1 text-[11.5px] text-muted-foreground">Dots mark where each eval was actually scored. Two models compared at two different thresholds can look further apart than they are.</p>
        {conf.error ? <p className="py-8 text-center text-[12.5px] text-state-err">{(conf.error as Error).message}</p>
          : !conf.data ? <Skeleton className="h-56" />
          : <LineSvg series={confSeries} xDomain={[0, 1]} xLabel="confidence" ariaLabel={`${metric} across confidence per eval`} />}
        <SeriesLegend series={confSeries} />
        {series.some((s) => s.best) && (
          <p className="mt-1.5 px-1 text-[11.5px] text-muted-foreground">
            {series.filter((s) => s.best).map((s, i) => (
              <span key={i} className="mr-3 inline-block"><span className="text-graphite-200">{s.label}</span>: F1 <span className="num">{num(s.operating.f1)}</span> at its threshold <span className="num">{s.score_threshold.toFixed(2)}</span>, best <span className="num">{num(s.best!.f1)}</span> at <span className="num">{s.best!.threshold.toFixed(2)}</span></span>
            ))}
          </p>
        )}
      </figure>
      <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-3">
        <figcaption className="mb-1 px-1">
          <span className="label text-[13px] font-bold uppercase tracking-[0.05em]">Precision–recall</span>
        </figcaption>
        <p className="mb-1 px-1 text-[11.5px] text-muted-foreground">All classes together, on each eval's deployed set. Up and to the right is better.</p>
        {!conf.data ? <Skeleton className="h-56" /> : <LineSvg series={prSeries} xDomain={[0, 1]} xLabel="recall" ariaLabel="Precision against recall per eval" />}
        <SeriesLegend series={prSeries} />
      </figure>
      <div className="xl:col-span-2">
        {tags.error ? <p className="text-[12.5px] text-state-err">{(tags.error as Error).message}</p>
          : !tags.data ? <Skeleton className="h-64" />
          : tags.data.curve_tags.length === 0 ? <p className="text-[12.5px] text-muted-foreground">None of these evals has a measured tag yet.</p>
          : <MeasureCurve url={url} tokens={tokens} tags={tags.data.curve_tags} />}
      </div>
      {(more || (conf.data?.notes?.length ?? 0) > 0) && (
        <p className="text-[11.5px] text-muted-foreground xl:col-span-2">
          {more && `Only the first ${MAX_SERIES} evals are drawn. `}{conf.data?.notes?.join(" ")}
        </p>
      )}
    </div>
  )
}

function MeasureCurve({ url, tokens, tags }: { url: string; tokens: string; tags: CompareTags["curve_tags"] }) {
  const [tag, setTag] = useState(tags[0].name)
  const def = tags.find((t) => t.name === tag) ?? tags[0]
  const [metric, setMetric] = useState(def.metrics[0]?.[0] ?? "")
  const m = def.metrics.some(([k]) => k === metric) ? metric : def.metrics[0]?.[0] ?? ""
  const q = useQuery({
    queryKey: ["ev-cmp-measure", url, tokens, tag, m],
    queryFn: () => tagCompare<CompareMeasure>(url, tokens, { mode: "measure_curve", tag, metric: m }),
    staleTime: 300_000,
  })
  const drawn = (q.data?.series ?? []).map((s, i) => ({ s, color: SERIES[i] })).filter((r, i) => i < MAX_SERIES && !r.s.absent && r.s.points.length)
  const series = drawn.map(({ s, color }) => ({
    label: s.label, color,
    pts: s.points.map((p) => ({ x: p.x, y: p.value, n: p.n })),
    band: s.points.map((p) => ({ x: p.x, lo: p.low ?? null, hi: p.high ?? null })),
  }))
  const xs = series.flatMap((s) => s.pts.map((p) => p.x)).filter((x) => Number.isFinite(x) && (!q.data || q.data.scale !== "log" || x > 0))
  const domain: [number, number] = xs.length ? [Math.min(...xs), Math.max(...xs)] : [0, 1]
  const absent = (q.data?.series ?? []).filter((s) => s.absent)
  return (
    <figure className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-3">
      <figcaption className="mb-1 flex flex-wrap items-center gap-3 px-1">
        <span className="label text-[13px] font-bold uppercase tracking-[0.05em]">Along a measured tag</span>
        <span className="ml-auto flex gap-2">
          <select value={tag} onChange={(e) => setTag(e.target.value)} aria-label="Tag" className="h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12px]">
            {tags.map((t) => <option key={t.name} value={t.name}>{t.label}</option>)}
          </select>
          <select value={m} onChange={(e) => setMetric(e.target.value)} aria-label="Metric" className="h-7 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5 text-[12px]">
            {def.metrics.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
        </span>
      </figcaption>
      <p className="mb-1 px-1 text-[11.5px] text-muted-foreground">Each point scores an equal share of that eval's own population, placed at the share's median value. Shaded: 95% interval.</p>
      {q.error ? <p className="py-8 text-center text-[12.5px] text-state-err">{(q.error as Error).message}</p>
        : !q.data ? <Skeleton className="h-56" />
        : <LineSvg series={series} xDomain={domain} xLog={q.data.scale === "log"} xFmt={(v) => fmtX(v, q.data!.x_format)} xLabel={q.data.unit || q.data.label} ariaLabel={`${q.data.metric_label} along ${q.data.label}`} />}
      <SeriesLegend series={series} />
      {absent.length > 0 && <p className="mt-1 px-1 text-[11.5px] text-muted-foreground">Not measured on: {absent.map((s) => s.label + (s.detail ? ` (${s.detail})` : "")).join(", ")}.</p>}
    </figure>
  )
}

// ── per-tag comparison (lazy) ──

export function TagCompareSection({ url, tokens }: { url: string; tokens: string }) {
  return (
    <Collapsible title="Per-tag comparison"
      note="The same evals, cut by one tag at a time: which model wins on night frames, on small boxes, on crowded scenes. Nothing is re-run; each column is re-scored from the match outcomes it already recorded.">
      <TagCompare url={url} tokens={tokens} />
    </Collapsible>
  )
}

function TagCompare({ url, tokens }: { url: string; tokens: string }) {
  const tags = useQuery({ queryKey: ["ev-cmp-tags", url, tokens], queryFn: () => tagCompare<CompareTags>(url, tokens, { mode: "tags" }), staleTime: 300_000 })
  const [tag, setTag] = useState("")
  const [metric, setMetric] = useState("")
  const [asked, setAsked] = useState<{ tag: string; metric: string } | null>(null)
  const list = tags.data?.tags ?? []
  const t = list.find((x) => x.name === tag) ?? list[0]
  const metrics = !tags.data ? [] : t?.kind === "box" ? tags.data.box_metrics : t?.kind === "person" ? tags.data.person_metrics : tags.data.frame_metrics
  const m = metrics.some(([k]) => k === metric) ? metric : metrics[0]?.[0] ?? ""
  const grid = useQuery({
    queryKey: ["ev-cmp-grid", url, tokens, asked?.tag, asked?.metric],
    queryFn: () => tagCompare<CompareTag>(url, tokens, { tag: asked!.tag, metric: asked!.metric }),
    enabled: !!asked,
    staleTime: 300_000,
  })
  if (tags.error) return <p className="text-[12.5px] text-state-err">Could not load the tag list: {(tags.error as Error).message}</p>
  if (!tags.data) return <Skeleton className="h-10" />
  if (!list.length) return <p className="text-[12.5px] text-muted-foreground">None of these evals can be sliced by a tag yet.</p>
  const g = grid.data
  const warnings = [...(g?.warnings ?? []), ...(g?.notes ?? [])]
  const scope: Record<string, string> = { box: " (box-wide)", person: " (per person)" }
  return (
    <div>
      <form className="mb-3 flex flex-wrap items-center gap-2 text-[12.5px]" onSubmit={(e) => { e.preventDefault(); if (t) setAsked({ tag: t.name, metric: m }) }}>
        <label className="text-muted-foreground" htmlFor="tagcmp-tag">tag</label>
        <select id="tagcmp-tag" value={t?.name ?? ""} onChange={(e) => setTag(e.target.value)} className="h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5">
          {list.map((x) => <option key={x.name} value={x.name}>{x.label}{scope[x.kind] ?? ""}{x.source === "auto" ? " · computed" : ""}</option>)}
        </select>
        <label className="text-muted-foreground" htmlFor="tagcmp-metric">metric</label>
        <select id="tagcmp-metric" value={m} onChange={(e) => setMetric(e.target.value)} className="h-8 rounded-[3px] border border-graphite-700 bg-graphite-950 px-1.5">
          {metrics.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select>
        <Button type="submit" size="sm">Compare</Button>
      </form>
      {grid.isFetching && <Skeleton className="h-32" />}
      {grid.error && <p className="text-[12.5px] text-state-err">{(grid.error as Error).message}</p>}
      {g && !grid.isFetching && (
        <>
          {warnings.map((w, i) => <p key={i} className="mb-2 rounded-[3px] border border-state-warn/40 bg-state-warn/5 px-3 py-2 text-[12px] text-graphite-200">{w}</p>)}
          <ScrollFade>
            <table className="w-full whitespace-nowrap text-[13px]">
              <thead className="bg-graphite-900">
                <tr>
                  <th className="px-3 py-2 text-left text-[12.5px] font-semibold">{g.label} — {g.metric_label}</th>
                  {g.columns.map((c, i) => <th key={i} className="px-3 py-2 text-right text-[12.5px] font-semibold">{c.label}{c.absent && <span className="ml-1 font-normal text-muted-foreground">(no such tag)</span>}</th>)}
                </tr>
              </thead>
              <tbody>
                {g.rows.map((r) => (
                  <tr key={r.value} className="border-t border-graphite-850">
                    <td className="px-3 py-1.5 font-medium">{r.value}</td>
                    {r.cells.map((c, i) => c.absent ? (
                      <td key={i} className="px-3 py-1.5 text-right italic text-muted-foreground">n/a</td>
                    ) : (
                      <td key={i} className={cn("px-3 py-1.5 text-right", c.is_best && "bg-graphite-850")}>
                        <span className={cn("num", c.is_best && "font-semibold text-fluoro")}>{c.value == null ? "—" : c.value.toFixed(4)}</span>
                        <span className="num block text-[11px] text-muted-foreground">{c.population ?? 0} {g.population_label}</span>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </ScrollFade>
        </>
      )}
    </div>
  )
}
