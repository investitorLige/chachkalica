import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Link, useSearchParams } from "react-router"
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query"
import { ArrowUpRight } from "lucide-react"
import { api } from "@/lib/api"
import { num } from "@/lib/format"
import { cn } from "@/lib/utils"
import { PageHeader } from "@/components/PageHeader"
import { ErrorPanel, TableSkeleton } from "@/components/data/ResourceTable"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { GT_COLOR, PRED_COLOR, type HardContext, type HardFrame, type HardRow } from "./evApi"
import { BoxStage, ConfidenceSlider, ConfidenceTicks, JumpBox, Legend, SideHeading, Toggle, useStepKeys, type DrawnBox } from "./Stage"

/**
 * The hardest images, hardest first, for any of the classic viewer's
 * sources: a trained model's val set (``?model=``), a training run's internal
 * runs (``?run=&run_name=``), or an eval's worst 10% (``?kind=&eval=``).
 * Boxes are the precomputed ones in the artifact; nothing is re-run.
 */
export function HardImages() {
  const [params] = useSearchParams()
  const shell = useMemo(() => {
    const q = new URLSearchParams()
    for (const k of ["model", "kind", "eval", "run", "run_name"]) { const v = params.get(k); if (v) q.set(k, v) }
    return q.toString()
  }, [params])
  const ctxQ = useQuery({
    queryKey: ["hard-images", shell],
    queryFn: () => api.get<HardContext>(`/api/hard-images?${shell}`),
    placeholderData: keepPreviousData,
    staleTime: 60_000,
  })
  if (ctxQ.error) return <ErrorPanel message={(ctxQ.error as Error).message} />
  if (!ctxQ.data) return <TableSkeleton />
  return <Viewer key={ctxQ.data.query} ctx={ctxQ.data} />
}

function Viewer({ ctx }: { ctx: HardContext }) {
  const [params, setParams] = useSearchParams()
  const n = ctx.images.length
  const start = Number.parseInt(params.get("start") ?? "0", 10)
  const index = Number.isFinite(start) ? Math.min(Math.max(start, 0), Math.max(n - 1, 0)) : 0
  const [cut, setCut] = useState(ctx.score_threshold ?? 0.25)
  const [showGt, setShowGt] = useState(true)
  const [showBoxes, setShowBoxes] = useState(true)
  const [names, setNames] = useState(true)
  const top = useRef<HTMLDivElement>(null)

  const go = useCallback((i: number) => {
    if (i < 0 || i >= n) return
    setParams((p) => { const q = new URLSearchParams(p); q.set("start", String(i)); return q }, { replace: true })
  }, [n, setParams])
  const step = useCallback((d: number) => go(Math.min(Math.max(index + d, 0), n - 1)), [go, index, n])
  const jump = useCallback((w: "first" | "last") => go(w === "first" ? 0 : n - 1), [go, n])
  const extra = useMemo(() => ({ g: () => setShowGt((v) => !v), l: () => setShowBoxes((v) => !v), n: () => setNames((v) => !v) }), [])
  useStepKeys(step, jump, extra)

  const fetchFrame = useCallback((i: number) => api.get<HardFrame>(`${ctx.urls.data}?${ctx.query}&index=${i}`), [ctx.urls.data, ctx.query])
  const frameQ = useQuery({
    queryKey: ["hard-frame", ctx.query, index],
    queryFn: () => fetchFrame(index),
    enabled: n > 0,
    placeholderData: keepPreviousData,
    // The image token inside expires after an hour.
    staleTime: 30 * 60_000,
  })
  const qc = useQueryClient()
  useEffect(() => {
    for (const j of [index + 1, index - 1]) {
      if (j < 0 || j >= n) continue
      qc.prefetchQuery({ queryKey: ["hard-frame", ctx.query, j], queryFn: () => fetchFrame(j), staleTime: 30 * 60_000 })
    }
  }, [index, n, ctx.query, fetchFrame, qc])

  const frame = frameQ.data && frameQ.data.index === index ? frameQ.data : null
  const imageSrc = frame ? `${ctx.urls.image}?${ctx.query}&image_token=${encodeURIComponent(frame.image_token)}` : null
  const preds = frame?.predictions ?? []
  const shown = preds.filter((b) => (b.confidence ?? 0) >= cut)
  const gt = frame?.ground_truth ?? []
  const boxes: DrawnBox[] = !frame || !showBoxes ? [] : [
    ...(showGt ? gt.map((b) => ({ box: b, color: GT_COLOR, label: b.class_name, dashed: true })) : []),
    ...shown.map((b) => ({ box: b, color: PRED_COLOR, label: `${b.class_name ?? ""} ${Math.round((b.confidence ?? 0) * 100)}%` })),
  ]
  const row = ctx.images[index]
  const thumb = (i: number) => ctx.urls.thumb && ctx.dataset
    ? `${ctx.urls.thumb}?${new URLSearchParams({ dataset: String(ctx.dataset.pk), name: ctx.images[i].name, w: "240" })}`
    : `${ctx.urls.image}?${ctx.query}&index=${i}`
  const fallback = (i: number) => `${ctx.urls.image}?${ctx.query}&index=${i}`
  const pickRun = (name: string) => setParams((p) => { const q = new URLSearchParams(p); q.set("run_name", name); q.delete("start"); return q })

  return (
    <div ref={top}>
      <PageHeader
        title={ctx.title}
        meta={
          <>
            <span><span className="num text-graphite-200">{n.toLocaleString()}</span> images, hardest first</span>
            {ctx.dataset && <span>on <span className="text-graphite-200">{ctx.dataset.name}</span></span>}
            <span>boxes saved by the {ctx.source === "eval" ? "eval" : "trainer"}; nothing is re-run</span>
          </>
        }
        actions={
          <>
            <Button variant="ghost" size="sm" asChild><a href={ctx.urls.classic}>Classic page <ArrowUpRight className="size-3.5" /></a></Button>
            {ctx.urls.tag_analytics && <Button size="sm" variant="outline" asChild><Link to={ctx.urls.tag_analytics}>Tag analytics</Link></Button>}
          </>
        }
      />

      {ctx.run_choices.length > 1 && (
        <nav aria-label="Internal run" className="mb-3 flex flex-wrap items-center gap-1 text-[12.5px]">
          <span className="label mr-1 text-[11.5px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">Internal run</span>
          {ctx.run_choices.map((c) => (
            <button key={c.run_name} onClick={() => pickRun(c.run_name)}
              className={cn("relative rounded-[3px] px-2.5 py-1.5", c.run_name === ctx.run_name ? "band-v bg-graphite-800 pl-3.5 text-foreground" : "text-graphite-200 hover:bg-graphite-900")}>
              {c.run_name} <span className="num text-muted-foreground">{c.count}</span>
            </button>
          ))}
        </nav>
      )}

      <p className="mb-3 max-w-[90ch] text-[12.5px] leading-relaxed text-muted-foreground">
        Ranked by <code className="num text-graphite-200">{ctx.metric || "difficulty"}</code>{ctx.metric_description ? <> — {ctx.metric_description}</> : null}.
        Ranked and saved at IoU ≥ <span className="num text-graphite-200">{ctx.iou_threshold ?? "—"}</span>, score ≥ <span className="num text-graphite-200">{ctx.score_threshold ?? "—"}</span>
        {ctx.operating_nms_threshold ? <>, class-aware NMS <span className="num text-graphite-200">{ctx.operating_nms_threshold}</span></> : null};
        up to <span className="num text-graphite-200">{ctx.max_display_predictions ?? 20}</span> highest-confidence predictions saved per image. The confidence slider only filters what is drawn.
      </p>

      {n === 0 ? <ErrorPanel message="No hard images recorded for this run." /> : (
        <>
          <DifficultyStrip rows={ctx.images} index={index} onPick={go} />
          <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
            <section aria-label="Image" className="min-w-0">
              <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-2">
                <ConfidenceSlider value={cut} onChange={setCut} step={0.001} />
                <div className="ml-auto flex items-center gap-1 text-[12.5px]">
                  <Toggle on={showGt} onClick={() => setShowGt((v) => !v)} k="G">Ground truth</Toggle>
                  <Toggle on={showBoxes} onClick={() => setShowBoxes((v) => !v)} k="L">Boxes</Toggle>
                  <Toggle on={names} onClick={() => setNames((v) => !v)} k="N" disabled={!showBoxes}>Names</Toggle>
                </div>
              </div>
              <BoxStage src={imageSrc} alt={row?.name ?? ""} boxes={boxes} names={names} loading={!frame && frameQ.isFetching}
                onPrev={() => step(-1)} onNext={() => step(1)} canPrev={index > 0} canNext={index < n - 1} />
            </section>
            <Side ctx={ctx} index={index} go={go} frame={frame} shown={shown.length} cut={cut} error={frameQ.error as Error | null} />
          </div>

          <section aria-label="All images" className="mt-8">
            <h2 className="label mb-2.5 text-[17px] font-bold uppercase tracking-[0.03em]">All {n.toLocaleString()} images</h2>
            <div className="grid grid-cols-[repeat(auto-fill,minmax(160px,1fr))] gap-2">
              {ctx.images.map((r, i) => (
                <button key={`${r.name}-${i}`} onClick={() => { go(i); top.current?.scrollIntoView({ behavior: "smooth" }) }}
                  aria-current={i === index ? "true" : undefined}
                  className={cn("group relative overflow-hidden rounded-[4px] bg-graphite-900 text-left focus-visible:outline-2 focus-visible:outline-fluoro", i === index && "band")}>
                  <img src={thumb(i)} alt={r.name} loading="lazy" className="aspect-[4/3] w-full object-cover"
                    onError={(e) => { const f = fallback(i); if (!e.currentTarget.src.endsWith(f)) e.currentTarget.src = f }} />
                  <span className="num absolute left-1 top-1 rounded-[2px] bg-black/75 px-1 text-[10.5px] text-graphite-200">#{i + 1} · {num(r.difficulty)}</span>
                  <span className="absolute inset-x-0 bottom-0 flex items-center gap-1 bg-gradient-to-t from-black/85 to-transparent px-2 pb-1.5 pt-5 text-[11px]">
                    <ErrorChips r={r} />
                  </span>
                </button>
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  )
}

function ErrorChips({ r }: { r: Pick<HardRow, "missed" | "false_positives" | "wrong_class"> }) {
  return (
    <>
      {!!r.missed && <span className="rounded-[2px] bg-state-err px-1 font-medium text-black">{r.missed} missed</span>}
      {!!r.false_positives && <span className="rounded-[2px] bg-chart-3 px-1 font-medium text-white">{r.false_positives} false</span>}
      {!!r.wrong_class && <span className="rounded-[2px] bg-state-warn px-1 font-medium text-black">{r.wrong_class} wrong class</span>}
    </>
  )
}

function breakdown(f: HardFrame): string | null {
  if (f.difficulty == null) return null
  if (f.f1 != null) {
    return `difficulty ${f.difficulty} = 1 − F1 ${f.f1} + 0.25 × localization penalty ${f.localization_penalty} · ${f.missed} missed, ${f.false_positives} false positive(s), ${f.wrong_class} wrong class`
  }
  return `difficulty ${f.difficulty} = ${f.missed} missed + ${f.false_positives} false positive(s) + ${f.wrong_class} wrong class + ${f.loc_error} localization slack`
}

function Side({ ctx, index, go, frame, shown, cut, error }: {
  ctx: HardContext; index: number; go: (i: number) => void; frame: HardFrame | null; shown: number; cut: number; error: Error | null
}) {
  const r = ctx.images[index]
  const saved = frame?.predictions.length ?? 0
  const total = frame?.num_predictions ?? saved
  return (
    <aside className="flex min-w-0 flex-col gap-4 lg:sticky lg:top-[120px] lg:max-h-[calc(100vh-140px)] lg:self-start lg:overflow-y-auto">
      <div className="rounded-md border border-graphite-800 bg-graphite-900 p-3">
        <JumpBox index={index} count={ctx.images.length} go={go} />
        <p className="num mt-2 break-all text-[12px] text-graphite-200">{frame?.image || r?.name}</p>
        {error && !frame && <p className="mt-2 text-[12px] text-state-err">{error.message}</p>}
        {frame && (
          <p className="mt-1 text-[12px] text-muted-foreground">
            <span className="num text-graphite-200">{total}</span> predictions{saved < total && <> (<span className="num">{saved}</span> highest-confidence saved)</>},
            {" "}<span className="num text-graphite-200">{shown}</span> drawn at ≥ {cut.toFixed(3)}, <span className="num text-graphite-200">{frame.ground_truth.length}</span> ground-truth boxes
          </p>
        )}
      </div>

      {r && (
        <section aria-label="This image">
          <SideHeading>This image</SideHeading>
          <dl className="grid grid-cols-3 gap-px overflow-hidden rounded-md bg-graphite-800 text-[12px]">
            {([["difficulty", r.difficulty], ["F1", r.f1], ["precision", r.precision], ["recall", r.recall], ["missed", r.missed], ["false pos.", r.false_positives],
              ["wrong class", r.wrong_class], ["loc. penalty", r.localization_penalty ?? r.loc_error], ["errors", r.total_errors]] as [string, number | null][]).map(([l, v]) => (
              <div key={l} className="bg-graphite-900 px-2.5 py-1.5">
                <dt className="text-[11px] text-muted-foreground">{l}</dt>
                <dd className={cn("num text-[14px]", (l === "missed" || l === "false pos." || l === "wrong class") && v ? "text-state-err" : "")}>{num(v)}</dd>
              </div>
            ))}
          </dl>
          {frame && breakdown(frame) && <p className="num mt-2 text-[11.5px] leading-relaxed text-muted-foreground">{breakdown(frame)}</p>}
        </section>
      )}

      {frame && frame.predictions.length > 0 && (
        <section aria-label="Saved predictions by confidence" className="pb-4">
          <SideHeading>Saved predictions by confidence</SideHeading>
          <ConfidenceTicks scores={frame.predictions.map((b) => b.confidence ?? 0)} cut={cut} />
        </section>
      )}
      {!frame && <Skeleton className="h-24" />}

      <Legend items={[[PRED_COLOR, "prediction"], [GT_COLOR, "ground truth", true]]} />
      <p className="text-[11.5px] leading-relaxed text-muted-foreground">
        <kbd className="num">←</kbd> <kbd className="num">→</kbd> step (<kbd className="num">⇧</kbd> by 10), <kbd className="num">Home</kbd>/<kbd className="num">End</kbd>, <kbd className="num">G</kbd> ground truth.
      </p>
    </aside>
  )
}

/**
 * Every hard image as a column, hardest on the left: height is its
 * difficulty; the strip under it marks misses (orange) and false positives
 * (magenta). Click or drag to scrub; the tape marks where you are.
 */
function DifficultyStrip({ rows, index, onPick }: { rows: HardRow[]; index: number; onPick: (i: number) => void }) {
  const wrap = useRef<HTMLDivElement>(null)
  const [hover, setHover] = useState<number | null>(null)
  const dragging = useRef(false)
  const n = rows.length
  const max = Math.max(1e-9, ...rows.map((r) => r.difficulty ?? 0))
  const at = (clientX: number) => {
    const r = wrap.current!.getBoundingClientRect()
    return Math.min(n - 1, Math.max(0, Math.floor(((clientX - r.left) / r.width) * n)))
  }
  const h = hover != null ? rows[hover] : null
  return (
    <div className="rounded-md border border-graphite-800 bg-graphite-900 px-3 pb-2 pt-2.5">
      <div className="mb-1.5 flex flex-wrap items-center gap-4 text-[11.5px] text-muted-foreground">
        <span className="label font-semibold uppercase tracking-[0.06em]">Difficulty, hardest first</span>
        <span className="flex items-center gap-1.5"><i className="inline-block size-2 bg-fluoro" />difficulty</span>
        <span className="flex items-center gap-1.5"><i className="inline-block size-2 bg-state-err" />has misses</span>
        <span className="flex items-center gap-1.5"><i className="inline-block size-2 bg-chart-3" />has false positives</span>
        <span className="num ml-auto">{h ? `#${hover! + 1} ${h.name} · ${num(h.difficulty)} · ${h.missed ?? 0} missed, ${h.false_positives ?? 0} false` : `max ${num(max)}`}</span>
      </div>
      <div ref={wrap} className="relative flex h-16 cursor-ew-resize touch-none select-none items-end gap-px"
        onPointerDown={(e) => { dragging.current = true; (e.target as HTMLElement).setPointerCapture(e.pointerId); onPick(at(e.clientX)) }}
        onPointerMove={(e) => { const i = at(e.clientX); setHover(i); if (dragging.current) onPick(i) }}
        onPointerUp={() => { dragging.current = false }}
        onPointerLeave={() => setHover(null)}
        role="slider" aria-label="Hard image" aria-valuemin={1} aria-valuemax={n} aria-valuenow={index + 1} tabIndex={-1}>
        {rows.map((r, i) => (
          <div key={i} className="relative flex h-full min-w-0 flex-1 flex-col justify-end">
            <span className={cn("block rounded-t-[1px] bg-fluoro", i === hover ? "opacity-100" : "opacity-70")} style={{ height: `${Math.max(3, ((r.difficulty ?? 0) / max) * 48)}px` }} />
            <span className="mt-0.5 flex h-1.5 gap-px">
              <span className={cn("flex-1", r.missed ? "bg-state-err" : "bg-graphite-800")} />
              <span className={cn("flex-1", r.false_positives ? "bg-chart-3" : "bg-graphite-800")} />
            </span>
          </div>
        ))}
        <div className="pointer-events-none absolute inset-y-[-3px] w-[5px] -translate-x-1/2"
          style={{ left: `${((index + 0.5) / n) * 100}%`, background: "linear-gradient(90deg, var(--fluoro) 0 1px, var(--tape) 1px 4px, var(--fluoro) 4px 5px)" }} />
      </div>
    </div>
  )
}
